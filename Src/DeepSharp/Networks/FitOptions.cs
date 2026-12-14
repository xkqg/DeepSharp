// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>How a loop trains: the seed every random draw is worked out from, how many epochs, how many rows a batch.</summary>
/// <remarks>
/// The seed is asked for and never assumed: it decides how the training rows are shuffled, which values a dropout leaves
/// out and — for a network described in Keras's words — what the layers start at, so it is what makes a run the same run
/// again, and the history and the saved network both say which it was. The rest follows Keras's <c>fit</c>: one epoch and
/// batches of thirty-two, unless said.
/// </remarks>
public sealed class FitOptions
{
    private readonly int _epochs = 1;
    private readonly int _batchSize = 32;
    private readonly double? _clipValue;
    private readonly int _stepEvery = 1;
    private readonly double? _average;

    /// <summary>Options for a run worked out from the given seed.</summary>
    /// <param name="seed">The number every random draw of the run is worked out from.</param>
    public FitOptions(long seed) => Seed = seed;

    /// <summary>The number every random draw of the run is worked out from.</summary>
    public long Seed { get; }

    /// <summary>How many times the loop goes over the training rows, at most; one, unless said.</summary>
    /// <exception cref="ArgumentOutOfRangeException">It is below one.</exception>
    public int Epochs
    {
        get => _epochs;
        init => _epochs = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "A run is at least one epoch.");
    }

    /// <summary>How many rows a batch holds, the last of an epoch holding what is left; thirty-two, unless said.</summary>
    /// <exception cref="ArgumentOutOfRangeException">It is below one.</exception>
    public int BatchSize
    {
        get => _batchSize;
        init => _batchSize = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "A batch holds at least one row.");
    }

    /// <summary>When the run stops before its last epoch, judged by the validation rows; never, unless said.</summary>
    public EarlyStopping? EarlyStopping { get; init; }

    /// <summary>The most norm a step's gradients may have together before the optimizer takes them; no clipping, unless said.</summary>
    /// <remarks>
    /// It is part of what a run is: a checkpoint records it, and a run going on from the checkpoint under another, or under
    /// none where it had one, is refused.
    /// </remarks>
    public GradientClip? GradientClip { get; init; }

    /// <summary>
    /// How far either side of nothing a gradient's value may reach before the optimizer takes it; no clipping by value, unless
    /// said. PyTorch's <c>clip_grad_value_</c>, Keras's <c>clipvalue</c>.
    /// </summary>
    /// <remarks>
    /// Each value beyond the bound is brought to it, before the whole norm is clipped, when it is. It is part of what a run
    /// is: a checkpoint records it, and a run going on from the checkpoint under another, or under none where it had one, is
    /// refused. A gradient that holds a value that is not a finite number is refused by name rather than clipped.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">It is not a finite number above nothing.</exception>
    public double? ClipValue
    {
        get => _clipValue;
        init => _clipValue = value.AboveNothing(nameof(value), "The bound a gradient's values are clipped to");
    }

    /// <summary>
    /// How many batches' gradients are added up and averaged into one step; a step every batch, unless said. Keras's
    /// <c>gradient_accumulation_steps</c>, Lightning's <c>accumulate_grad_batches</c>.
    /// </summary>
    /// <remarks>
    /// The step is taken from the mean of the gradients of the batches in its window — clipped, when the run clips — and a window
    /// never goes across the end of an epoch: the last batches of an epoch are stepped as a window of however many are left. The
    /// network is trained on a batch at a time all the same, so a normalisation counts each batch on its own. A run cancelled
    /// in the middle of a window leaves the window unstepped. It is part of what a run is: a checkpoint records it.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">It is below one.</exception>
    public int StepEvery
    {
        get => _stepEvery;
        init => _stepEvery = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "A step is taken from at least one batch.");
    }

    /// <summary>
    /// The share of an exponential moving average of the weights each step keeps, from nothing to below one; no average,
    /// unless said. Keras's <c>ema_momentum</c>, PyTorch's <c>get_ema_multi_avg_fn</c> decay.
    /// </summary>
    /// <remarks>
    /// After every step the average of each parameter is its last times this share plus the parameter times what is left of it —
    /// the first being the parameter itself — and when the run has finished, the network holds the averages in place of the
    /// weights, running statistics aside. Every epoch is judged by the weights as they are, unless the epochs are
    /// <see cref="JudgedByAverage"/>. The average is part of a checkpoint, so a run goes on from one with it; while the epochs are
    /// judged by the weights as they are, it cannot be asked for beside restoring the best epoch's weights, which would then be
    /// a second answer to what the run ends holding.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">It is not a share above nothing and below one.</exception>
    public double? Average
    {
        get => _average;
        init => _average = value is null || (value.Value > 0 && value.Value < 1)
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "The share an average of the weights keeps of itself is above nothing and below one.");
    }

    /// <summary>
    /// Whether every epoch is judged by the <see cref="Average"/> of the weights rather than by the weights as they are; by the
    /// weights as they are, unless said.
    /// </summary>
    /// <remarks>
    /// Judged by the average, an epoch's validation loss is the loss of the network holding the averages — running statistics
    /// aside, as the network ends holding them — so early stopping watches the weights the run will end with, and restoring the
    /// best epoch brings back that epoch's averages: the one answer to what the run ends holding, as timm's training and Keras's
    /// <c>SwapEMAWeights</c> judge a model that keeps an average. The run still trains the weights as they are, step by step, so
    /// the steps it takes are the steps of the run that judges by them. Said without an average, there is nothing to judge by,
    /// and the run is refused.
    /// </remarks>
    public bool JudgedByAverage { get; init; }

    /// <summary>
    /// The layers whose workings are thrown away after their forward pass and worked out again when the way back reaches them; none,
    /// unless said.
    /// </summary>
    /// <remarks>
    /// What a recomputed layer held while the rest of the pass went on is not held, so a larger batch fits in the same memory, at the
    /// price of one more forward pass of those layers. It is the same run to the bit, so it is no part of what a checkpoint records. A
    /// path the network has no layer at is refused. It pays for layers whose workings are larger than what they make — attention, a
    /// recurrent layer, a block — and little for a stack of dense layers.
    /// </remarks>
    public Recompute? Recompute { get; init; }

    /// <summary>
    /// How the loss is scaled so that small gradients survive an engine that keeps its work in a narrow width, with a step skipped and
    /// the scale lowered when its gradients are not numbers; no scaling, unless said. PyTorch's <c>GradScaler</c>.
    /// </summary>
    /// <remarks>
    /// A scale that is a power of two scales and scales down again without losing a digit, so a run that scales is the run that does not,
    /// to the bit, wherever nothing overflows. It is part of what a run is: a checkpoint records it and where it had got to, and a run
    /// going on from the checkpoint under another, or under none, is refused. A run that scales and meets a loss that is not a number
    /// skips the step it belongs to as it skips a step whose gradients are not numbers, where a run that does not stops.
    /// </remarks>
    public LossScale? LossScale { get; init; }

    /// <summary>
    /// Where the arithmetic runs — the training passes, the looks at the validation rows and the report's measures; the light
    /// engine that ships with DeepSharp and needs nothing installed, unless said.
    /// </summary>
    /// <remarks>
    /// Which engine a run takes when none is named is said here and nowhere else: the options hold the light engine from the
    /// start, and one handed in as nothing leaves them holding it.
    /// </remarks>
    [AllowNull]
    public ITensorBackend Backend
    {
        get;
        init => field = value ?? CpuBackend.Light();
    } = CpuBackend.Light();

    /// <summary>Where a checkpoint goes at the end of an epoch, and which epochs keep one; none, unless said.</summary>
    public Checkpoints? Checkpoints { get; init; }

    /// <summary>What stops the run before its next batch, or before it looks at the validation rows; nothing stops it, unless said.</summary>
    /// <remarks>
    /// It is read before every batch and before every look at the validation rows, and a read draws nothing, so a run it never
    /// stops is the run without it, to the last bit. Once it is cancelled the run throws an
    /// <see cref="OperationCanceledException"/> carrying it, and returns nothing: no history, and no best epoch put back — the
    /// network holds what the last batch it finished left it, and the optimizer remembers the steps it took up to there, so
    /// fitting it again goes on from there, not from its start. A checkpoint taken before is as it was taken, and a run gone
    /// on from it is the run that never stopped.
    /// </remarks>
    public CancellationToken Cancellation { get; init; }

    /// <summary>
    /// What is handed every epoch as it ends — once it is judged and its checkpoint kept, before the next one begins — on the
    /// thread the run trains on; nothing, unless said.
    /// </summary>
    /// <remarks>
    /// It is called in order, once an epoch, and waited for: what it is handed never changes, and a callback that only looks
    /// at the run leaves every number as it is. One that throws abandons the run as a cancel does — nothing is returned, no
    /// best epoch put back — and its exception reaches the caller as it was thrown.
    /// </remarks>
    public Action<Epoch>? OnEpoch { get; init; }

    /// <summary>A checkpoint to go on from, as if the run had never stopped there; a run from its first epoch, unless said.</summary>
    /// <remarks>
    /// The run goes on under the seed, the batch size, the early stopping and the clip the checkpoint was taken under, on the
    /// engine it was taken on, and is refused under any other, each difference named, since it would be another run: the
    /// batch size decides which rows every step takes, the early stopping where the run ends, the clip how far every step
    /// moves, and the engine how every step's totals are rounded — the same engine, in the same version, on the same device, as far as the engine names them. It goes on to as
    /// many epochs as <see cref="Epochs"/> says, more than the checkpoint's run was given too. A checkpoint read from a file
    /// 0.4.0 wrote records only its seed, and goes on under whatever batch size and early stopping, and on whatever engine,
    /// it is handed.
    /// </remarks>
    public Checkpoint? ResumeFrom { get; init; }
}

/// <summary>
/// Stops a run once the number it watches stops improving — its validation loss, unless said — and brings back the weights of
/// its best epoch when asked: Keras's <c>EarlyStopping</c>.
/// </summary>
/// <remarks>
/// As Keras has it: every epoch the wait grows by one; an epoch whose number is better than the best by more than
/// <see cref="MinDelta"/> is the new best and the wait starts again; an epoch after the first that is not, once the wait
/// has reached <see cref="Patience"/>, is the last. With <see cref="RestoreBest"/>, the network ends the run holding what
/// it held at the end of its best epoch — every slot, running statistics too — whether the run stopped early or not.
/// </remarks>
public sealed class EarlyStopping
{
    private readonly double _minDelta;
    private readonly int _patience;

    /// <summary>How far the number watched has to improve on the best for an epoch to count as better; nothing, unless said.</summary>
    /// <exception cref="ArgumentOutOfRangeException">It is below nothing, or not a number.</exception>
    public double MinDelta
    {
        get => _minDelta;
        init => _minDelta = value.AtLeastNothing(nameof(value), "The least fall that counts");
    }

    /// <summary>How many epochs without a better one the run waits before it stops; none, unless said.</summary>
    /// <exception cref="ArgumentOutOfRangeException">It is below nothing.</exception>
    public int Patience
    {
        get => _patience;
        init => _patience = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "Patience is a number of epochs, at least none.");
    }

    /// <summary>Whether the run ends holding its best epoch's weights rather than its last; its last, unless said.</summary>
    public bool RestoreBest { get; init; }

    /// <summary>What every epoch is judged by, and which way is better; the validation loss, lower being better, unless said.</summary>
    /// <remarks>
    /// <see cref="MinDelta"/> is measured in the judge's own number: how far it has to fall below the best, or to rise above it
    /// for a judge whose number is better higher, for an epoch to count as better.
    /// </remarks>
    public EpochJudge Watching { get; init; } = new ValidationLossJudge();
}

/// <summary>Which way a number an epoch is judged by is better.</summary>
public enum BetterWhen
{
    /// <summary>The lower the better, as a loss or an error is.</summary>
    Lower,

    /// <summary>The higher the better, as an accuracy or an R² is.</summary>
    Higher,
}

/// <summary>
/// What an epoch is judged by, once its weights have been stepped: the number early stopping waits on and the best epoch is
/// chosen by — Keras's <c>monitor</c> and <c>mode</c>. It only chooses an epoch; it changes nothing the network learns.
/// </summary>
/// <remarks>
/// It is asked once an epoch, with the network holding what the epoch is judged by — the average of its weights, where the run
/// judges by the average — and handed the validation rows and the loss on them, so a judge of the loss works out nothing again.
/// </remarks>
public abstract class EpochJudge
{
    /// <summary>What it judges by, as a refusal and a checkpoint name it.</summary>
    public abstract string Name { get; }

    /// <summary>Which way its number is better.</summary>
    public abstract BetterWhen Direction { get; }

    /// <summary>The number an epoch is judged by.</summary>
    /// <param name="network">The network, holding what the epoch is judged by.</param>
    /// <param name="rows">The validation rows.</param>
    /// <param name="loss">The loss on them, each row by its weight.</param>
    /// <param name="backend">Where the arithmetic runs.</param>
    /// <returns>The number: a finite one, or the run is refused.</returns>
    public abstract double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend);

    /// <summary>The number the members of a <see cref="JointFit"/> are judged by together, once each has stepped the epoch.</summary>
    /// <param name="members">Every member, in order, each holding what its epoch is judged by, with its own validation rows.</param>
    /// <returns>The number: a finite one, or the fit is refused.</returns>
    /// <remarks>
    /// Unless a judge says otherwise, the mean of what it makes of each member on that member's own validation rows: rows the member
    /// did not learn from, so no member is judged on a row it was trained on.
    /// </remarks>
    public virtual double Judged(IReadOnlyList<JudgedMember> members)
    {
        ArgumentNullException.ThrowIfNull(members);

        return members.Average(member => Judged(member.Network, member.Rows, member.Loss, member.Backend));
    }

    /// <summary>Refuses a number that no epoch can be judged by.</summary>
    /// <param name="watched">What this judge said of the epoch.</param>
    /// <param name="epoch">The epoch, counted from nought.</param>
    /// <returns>The number, when it is finite.</returns>
    /// <exception cref="InvalidOperationException">It is not a finite number.</exception>
    internal double Finite(double watched, int epoch) =>
        double.IsFinite(watched)
            ? watched
            : throw new InvalidOperationException(string.Create(
                CultureInfo.InvariantCulture,
                $"Epoch {epoch + 1} is judged by {Name}, which said {watched}, not a finite number: no epoch can be judged by it."));
}

/// <summary>One member of a joint fit as its judge is handed it at the end of an epoch.</summary>
/// <param name="Network">The network, holding what the epoch is judged by.</param>
/// <param name="Rows">Its validation rows.</param>
/// <param name="Loss">Its loss on them, each row by its weight.</param>
/// <param name="Backend">Where its arithmetic runs.</param>
public readonly record struct JudgedMember(CompiledNetwork Network, TrainingData Rows, double Loss, ITensorBackend Backend);

/// <summary>Judges every epoch by its loss on the validation rows, lower being better: what a run is judged by unless it says otherwise.</summary>
public sealed class ValidationLossJudge : EpochJudge
{
    /// <inheritdoc />
    public override string Name => "the validation loss";

    /// <inheritdoc />
    public override BetterWhen Direction => BetterWhen.Lower;

    /// <inheritdoc />
    public override double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend) => loss;
}

/// <summary>
/// Clips a step's gradients by their norm together, before the optimizer takes them: PyTorch's <c>clip_grad_norm_</c>,
/// in the norm of two.
/// </summary>
/// <remarks>
/// As PyTorch has it: the whole norm is the norm of every parameter's gradient's own norm, and when the most norm over the
/// whole norm plus a millionth is below one, every gradient is scaled by it, so their whole norm comes to just under the most.
/// Otherwise the gradients pass untouched, to the last bit, so a clip the gradients never reach leaves a run as it is without
/// one. The norm is worked out on the run's engine through its own arithmetic — each gradient's squares averaged and counted
/// back up — and added up beside it, so it runs on any engine. Clipping each value on its own is <see cref="FitOptions.ClipValue"/>,
/// worked out from the engine's own comparisons, so an engine is not asked for a clamp of its own.
/// </remarks>
public sealed class GradientClip
{
    /// <summary>A clip of the gradients to the given norm together.</summary>
    /// <param name="maxNorm">The most norm the gradients may have together.</param>
    /// <exception cref="ArgumentOutOfRangeException">It is not a number above nothing.</exception>
    public GradientClip(double maxNorm) =>
        MaxNorm = maxNorm.AboveNothing(nameof(maxNorm), "The most norm gradients are clipped to");

    /// <summary>The most norm the gradients may have together.</summary>
    public double MaxNorm { get; }

    /// <summary>The gradients a step takes: scaled down to the most norm when their whole norm is above it, and those handed otherwise.</summary>
    /// <param name="gradients">Their gradients, as the pass worked them out: each tensor once, as PyTorch's parameters are each counted once, however many places hold it.</param>
    /// <param name="backend">The backend the arithmetic runs on, which records nothing.</param>
    /// <param name="squares">The sum of the squares of every value of the gradients when it has been worked out already, as a run that scales its loss does to know they are numbers; nothing to have it worked out here.</param>
    /// <returns>The gradients the optimizer takes.</returns>
    internal Gradients Clipped(Gradients gradients, ITensorBackend backend, double? squares = null)
    {
        var tensors = gradients.Tensors.ToArray();
        var coefficient = MaxNorm / (Math.Sqrt(squares ?? gradients.Squares(backend)) + 1e-6);

        if (coefficient >= 1 || double.IsNaN(coefficient))
        {
            return gradients;
        }

        var scale = backend.Fill(new Shape(), (float)coefficient);

        return new Gradients(tensors.ToDictionary(tensor => tensor, tensor => backend.Scale(gradients[tensor], scale)));
    }
}

/// <summary>Where a run's checkpoints go, and which epochs keep one: every epoch, or those that improved on the best.</summary>
/// <param name="keep">What is done with each checkpoint: kept in a list, written to a file.</param>
/// <remarks>
/// A checkpoint is taken at the end of an epoch and holds what the run needs to go on from there, as Keras's
/// <c>ModelCheckpoint</c> keeps the model and its optimizer, with the seed, the batch size, the early stopping and the clip
/// the run went under and the engine it was on, which a run going on from it is held to; every epoch keeps one, unless only the
/// best are asked for, which the validation rows judge.
/// </remarks>
public sealed class Checkpoints(Action<Checkpoint> keep)
{
    private readonly Action<Checkpoint> _keep = keep ?? throw new ArgumentNullException(nameof(keep));

    /// <summary>Whether only an epoch whose validation loss is the best so far keeps a checkpoint; every epoch, unless said.</summary>
    public bool BestOnly { get; init; }

    internal void Keep(Checkpoint checkpoint) => _keep(checkpoint);
}
