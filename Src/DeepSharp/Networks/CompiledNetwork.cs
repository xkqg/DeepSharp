// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>
/// A network with what it is trained by — an optimizer, a loss, a learning-rate schedule — ready to be fitted to rows and
/// to predict: what Keras's <c>compile</c> makes.
/// </summary>
/// <remarks>
/// Only a compiled network is fitted, so nothing trains without a loss somebody named. <see cref="Fit"/> is the one loop:
/// the training rows shuffled afresh every epoch and taken a batch at a time, each batch through a recording pass of its
/// own, the optimizer's step, the validation rows looked at once an epoch and never trained on.
/// </remarks>
public sealed partial class CompiledNetwork
{
    private const string NotBuilt =
        "A network described in Keras's words is built at its first Fit, from the shape of the rows it learns from and the run's seed, and this one has not been fitted yet. "
        + "To hold it now, lower the description with Lower(shape, new RandomStream(seed)) — without a last activation its loss applies itself, which compiling leaves out — "
        + "and compile that: fitted under the same seed, it starts and trains as this one would.";

    private readonly Sequential? _description;
    private Network? _network;
    private Shape? _takes;

    internal CompiledNetwork(Network network, Optimizer optimizer, Loss loss, LearningRateSchedule? schedule)
        : this(optimizer, loss, schedule) => _network = network;

    internal CompiledNetwork(Sequential description, Optimizer optimizer, Loss loss, LearningRateSchedule? schedule)
        : this(optimizer, loss, schedule) => _description = description;

    private CompiledNetwork(Optimizer optimizer, Loss loss, LearningRateSchedule? schedule)
    {
        optimizer.Validate();
        Optimizer = optimizer;
        Loss = loss;
        Schedule = schedule ?? new ConstantRate();
    }

    /// <summary>The network. One described in Keras's words is built at its first fit, from the shape of the rows it learns from and the run's seed.</summary>
    /// <exception cref="InvalidOperationException">It is described in Keras's words, and has not been fitted yet.</exception>
    public Network Network => _network ?? throw new InvalidOperationException(NotBuilt);

    /// <summary>What moves its parameters.</summary>
    public Optimizer Optimizer { get; }

    /// <summary>What it is trained to bring down.</summary>
    public Loss Loss { get; }

    /// <summary>How the rate changes from epoch to epoch.</summary>
    public LearningRateSchedule Schedule { get; }

    /// <summary>Trains the network on the training rows, looking at the validation rows once an epoch.</summary>
    /// <param name="train">The rows it learns from.</param>
    /// <param name="validation">The rows it is judged by at the end of every epoch, and never trained on; nothing for none.</param>
    /// <param name="options">
    /// The seed, the epochs, the batches, early stopping, a clip of the gradients, the engine, checkpoints, a checkpoint to go
    /// on from — under the seed, the batch size, the early stopping and the clip it was taken under, on the engine it was taken on, and to as many epochs as asked.
    /// </param>
    /// <returns>What the run did, epoch by epoch.</returns>
    /// <exception cref="ArgumentException">
    /// There are no training rows; early stopping or keeping only the best checkpoints is asked for without validation rows,
    /// which is what judges an epoch; a row's answers are not ones the loss could have meant; the rows' examples are of
    /// another shape than a network described in Keras's words takes; or the checkpoint to go on from was taken under another
    /// seed, another batch size, other early stopping or another clip, or on another engine — each difference named — or of another
    /// network. Nothing is built, restored or trained before all of that is checked.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// A batch's loss, or an epoch's validation loss, is not a finite number: something upstream went wrong, and training on it
    /// would learn nothing, as judging an epoch by it would say nothing.
    /// </exception>
    /// <exception cref="OperationCanceledException">
    /// The options' <see cref="FitOptions.Cancellation"/> was cancelled, which is read before every batch and before every look
    /// at the validation rows. Nothing is returned, and no best epoch is put back: the network holds what the last batch it
    /// finished left it, and the optimizer remembers the steps it took up to there, so a fit of it again goes on from there
    /// rather than from its start. A checkpoint taken before is as it was taken; a run gone on from it is the run that never
    /// stopped.
    /// </exception>
    /// <remarks>
    /// Each epoch, once judged and its checkpoint kept, is handed to <see cref="FitOptions.OnEpoch"/> on this thread before the
    /// next begins; an exception it throws abandons the run as a cancel does, and reaches the caller as it was thrown.
    /// </remarks>
    public History Fit(TrainingData train, TrainingData? validation, FitOptions options)
    {
        ArgumentNullException.ThrowIfNull(train);
        ArgumentNullException.ThrowIfNull(options);

        if (train.Count == 0)
        {
            throw new ArgumentException("A network is trained on at least one row.", nameof(train));
        }

        var watched = validation is { Count: > 0 };

        if (!watched && (options.EarlyStopping is not null || options.Checkpoints is { BestOnly: true }))
        {
            throw new ArgumentException(
                "Early stopping and keeping only the best checkpoints judge each epoch by its validation rows, and there are none.", nameof(validation));
        }

        if (options.JudgedByAverage && options.Average is null)
        {
            throw new ArgumentException(
                $"Epochs are judged by the average of the weights only where the run keeps one: give it an {nameof(FitOptions.Average)}, or judge them by the weights as they are.",
                nameof(options));
        }

        if (options.Average is not null && !options.JudgedByAverage && options.EarlyStopping is { RestoreBest: true })
        {
            throw new ArgumentException(
                "An average of the weights and restoring the best epoch's weights both say what the run ends holding, and are not asked for together "
                + $"while each epoch is judged by the weights as they are: set {nameof(FitOptions.JudgedByAverage)}, and the best epoch is the best average.",
                nameof(options));
        }

        RequireAnswers(train);

        if (watched)
        {
            RequireAnswers(validation!);
        }

        var takes = Takes(train, watched ? validation : null);

        if (options.ResumeFrom?.State.Unlike(options) is { } unlike)
        {
            throw new ArgumentException(unlike, nameof(options));
        }

        var network = _network ?? _description!.Lower(takes!.Value, new RandomStream(options.Seed));

        RequireRules(network);

        if (options.ResumeFrom is { } from)
        {
            RequireSlots(network, from.State);
        }

        RequireRecomputable(network, options);

        _network = network;
        _takes = takes;

        var loop = new Loop(this, options);
        var epochs = new List<Epoch>();
        Judgement? judgement = null;

        if (options.ResumeFrom is { } resume)
        {
            judgement = loop.Resume(resume.State, epochs, watched);
            RequireTheRatesTheEpochsRanAt(epochs);
        }

        for (var number = epochs.Count; number < options.Epochs && judgement is not { Stops: true }; number++)
        {
            var rate = Schedule.RateAfter([.. epochs.Select(each => each.Loss)], Optimizer.Rate);
            var trained = loop.Train(train, number, rate);
            var judging = watched ? loop.Evaluate(validation!, number) : (Judging?)null;

            epochs.Add(new Epoch(number, trained.Loss, judging?.Loss, rate) { Skipped = trained.Skipped, Watched = judging?.Watched });

            var improved = false;

            if (judging is { Watched: var judged })
            {
                judgement = judgement?.After(number, judged, options.EarlyStopping) ?? Judgement.First(number, judged);
                improved = judgement.BestEpoch == number;

                if (improved && options.EarlyStopping is { RestoreBest: true })
                {
                    judgement = judgement with { BestSlots = options.JudgedByAverage ? loop.AveragedSlots() : loop.Slots() };
                }
            }

            if (options.Checkpoints is { } checkpoints && (!checkpoints.BestOnly || improved))
            {
                checkpoints.Keep(loop.Checkpoint(epochs, judgement));
            }

            options.OnEpoch?.Invoke(epochs[^1]);
        }

        // The best epoch, where the run restores it, is what it ends holding — the best average, when epochs were judged by the
        // average — and the averages take the weights' place otherwise.
        var restored = options.EarlyStopping is { RestoreBest: true } && judgement?.BestSlots is not null;

        if (restored)
        {
            loop.Restore(judgement!.BestSlots!);
        }
        else
        {
            loop.ApplyAverages();
        }

        return new History(options.Seed, epochs, judgement?.BestEpoch, judgement is { Stops: true } ? Stopping.NoLongerImproving : Stopping.AllEpochsRan)
        {
            EpochHeld = restored ? judgement!.BestEpoch : epochs[^1].Number,
        };
    }

    // The layers a run is asked to work out again are layers the network has, by the path each stands at: checked before anything is
    // built, restored or trained.
    private static void RequireRecomputable(Network network, FitOptions options)
    {
        if (options.Recompute is not { Paths: { } asked })
        {
            return;
        }

        var held = network.HeldLayers().Select(layer => layer.Path).ToArray();

        if (asked.FirstOrDefault(path => !held.Contains(path)) is { } missing)
        {
            throw new ArgumentException(
                $"The layer '{missing}' is asked to be worked out again, and this network has no layer at that path; it holds {string.Join(", ", held.Select(path => $"'{path}'"))}.",
                nameof(options));
        }
    }

    // The epochs a checkpoint holds ran at rates, and a run that goes on under another schedule or another rate would take rates they
    // did not: each epoch's rate is the schedule's for the losses before it, bit for bit, or the run is refused naming the epoch.
    private void RequireTheRatesTheEpochsRanAt(IReadOnlyList<Epoch> epochs)
    {
        var losses = new List<double>();

        foreach (var epoch in epochs)
        {
            var rate = Schedule.RateAfter(losses, Optimizer.Rate);

            if (!rate.Equals(epoch.LearningRate))
            {
                throw new ArgumentException(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"The checkpoint's epoch {epoch.Number + 1} ran at the rate {epoch.LearningRate}, and this run's schedule and rate would have given {rate}: a run goes on under the schedule and the rate it began with."),
                    "options");
            }

            losses.Add(epoch.Loss);
        }
    }

    /// <summary>What the network predicts for the given rows: an evaluation pass, through the loss's output activation.</summary>
    /// <param name="features">The rows, as the network takes them.</param>
    /// <param name="backend">Where the arithmetic runs.</param>
    /// <returns>A row of predictions for each row: numbers, shares or probabilities, as the loss has them.</returns>
    /// <remarks>The network's own <see cref="Network.Predict"/>, through this loss.</remarks>
    public Tensor Predict(Tensor features, ITensorBackend backend)
    {
        ArgumentNullException.ThrowIfNull(features);
        ArgumentNullException.ThrowIfNull(backend);

        return Network.Predict(features, Loss, backend);
    }

    // The shape of one example a network described in Keras's words takes — its input, stated; or taken from the rows of its
    // first fit and kept — with the rows held to it; nothing for a network written as code, whose layers say what they take.
    private Shape? Takes(TrainingData train, TrainingData? validation)
    {
        if (_description is null)
        {
            return null;
        }

        var takes = _takes ?? _description.InputShape ?? Example(train);

        RequireExamples(train, takes, nameof(train));

        if (validation is not null)
        {
            RequireExamples(validation, takes, nameof(validation));
        }

        return takes;
    }

    private static Shape Example(TrainingData rows) => rows.Features.Shape.Example;

    private static void RequireExamples(TrainingData rows, Shape takes, string name)
    {
        var each = Example(rows);

        if (each != takes)
        {
            throw new ArgumentException($"This network takes each example as {takes}, and was handed examples of {each}.", name);
        }
    }

    // A checkpoint goes on from where it left this network alone: the same slots by path, each of the same shape — checked
    // before a single slot is replaced, so a refused checkpoint leaves the network as it was.
    private static void RequireSlots(Network network, Resumable state)
    {
        var named = network.Slots().ToArray();

        if (named.Length != state.Slots.Count || named.Any(slot => !state.Slots.TryGetValue(slot.Path, out var kept) || kept.Shape != slot.Slot.Value.Shape))
        {
            throw new ArgumentException("The checkpoint was taken of another network: its slots are not this one's.", "options");
        }

        var held = HeldPaths(network);

        if (state.Held is { } was && !was.SequenceEqual(held))
        {
            throw new ArgumentException(
                $"The checkpoint was taken of a network whose {Held([.. was])}, and going on with a network whose {Held(held)} would learn otherwise.", "options");
        }

        if (state.RateShares is { } shared && !Shared(network).SequenceEqual(shared))
        {
            throw new ArgumentException(
                $"The checkpoint was taken of a network whose {Rates(shared)}, and going on with a network whose {Rates(Shared(network))} would move every step otherwise.", "options");
        }
    }

    // A bound is held per unit, and a transposed convolution's numbers are not laid out by unit: the rules a network carries are
    // checked before anything is built, restored or trained.
    private static void RequireRules(Network network)
    {
        foreach (var held in network.HeldLayers().Select(each => each.Layer).Prepend(network))
        {
            if (held is TransposedConvolution { Weight.Rules.MaxNorm: not null })
            {
                throw new ArgumentException(
                    $"A bound on the numbers of a {held.GetType().Name} is not held: its kernel is laid out by the channels it takes, not by each unit it makes, so the norm of a unit is no column of it.",
                    nameof(network));
            }
        }
    }

    // Every row's answers are asked of the loss before anything is trained on them, and a refused row is named as the rows
    // name it.
    private void RequireAnswers(TrainingData rows)
    {
        var width = rows.Answers.Shape[1];
        var answers = rows.Answers.Values;

        for (var row = 0; row < rows.Count; row++)
        {
            var values = new double[width];

            for (var at = 0; at < width; at++)
            {
                values[at] = answers[(row * width) + at];
            }

            if (Loss.Refusal(values) is { } refusal)
            {
                throw new ArgumentException($"{rows.NameOf(row)} cannot be trained on by this loss: {refusal}", nameof(rows));
            }
        }
    }

    // The paths of the parameters held still, in the order of the paths: what a checkpoint is taken under.
    internal static string[] HeldPaths(Network network) =>
        [.. network.Slots().Where(named => named.Slot is Parameter { Learns: false }).Select(named => named.Path).Order(StringComparer.Ordinal)];

    // The share of the run's rate each parameter that has one moves at, by path in the order of the paths: what a checkpoint is taken under.
    internal static IReadOnlyDictionary<string, double> Shared(Network network) =>
        network.Slots()
            .Where(named => named.Slot is Parameter { Rules.RateShare: not null })
            .OrderBy(named => named.Path, StringComparer.Ordinal)
            .ToDictionary(named => named.Path, named => ((Parameter)named.Slot).Rules.RateShare!.Value, StringComparer.Ordinal);

    // Which parameters a refusal says move at a share of the rate: the paths and their shares, or that none does.
    private static string Rates(IReadOnlyDictionary<string, double> shares) =>
        shares.Count == 0
            ? "parameters all moved at the whole rate"
            : $"parameters {string.Join(", ", shares.Select(each => string.Create(CultureInfo.InvariantCulture, $"'{each.Key}' moved at {each.Value} of the rate")))}";

    // Which parameters a refusal says are held still: the paths, or that none is.
    private static string Held(string[] paths) => paths.Length == 0 ? "parameters all learned" : $"parameters {string.Join(", ", paths.Select(path => $"'{path}'"))} were held still";

    // What an epoch of the loop came to: its loss, and how many of its steps were skipped because their gradients were not numbers.
    private readonly record struct Trained(double Loss, int Skipped);

    // What an epoch was judged by: its loss on the validation rows, and the number the run's judge made of it.
    private readonly record struct Judging(double Loss, double Watched);
}
