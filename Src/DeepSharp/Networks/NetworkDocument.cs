// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Reflection;
using System.Text.Json;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>
/// How a network is written into a file and read back: its layers by the kinds they are registered under and the settings
/// they are rebuilt from, every slot's numbers by its path, its loss by name — and, for a checkpoint, everything a run
/// needs to go on.
/// </summary>
/// <remarks>
/// Each part is written as an object into a file somebody else holds together — a network beside its pipeline, say — and
/// read back from that file's text by the key it stands under, so every fault is named at the line and column of the file
/// itself, all at once. The numbers are written as JSON numbers in the shortest form that reads back to the same float,
/// so a network read back is the same network to the last bit, and a value that is not a finite number is not written at
/// all. Each part names its own version; a part newer than this library is refused whole.
/// </remarks>
public static class NetworkDocument
{
    /// <summary>The version of the network's part of a file — and of a checkpoint's training part — this library writes and reads up to.</summary>
    /// <remarks>
    /// It goes up when a part can say something an older library would not understand, so that library names the newer
    /// version rather than the key it does not know. In the second, the network's part says which features held one value on
    /// every training row, and a convolution whose window is padded as 'same' says so with the word; a checkpoint's training
    /// part says the batch size, the early stopping and the engine its run went under. In the third, a checkpoint's training
    /// part says the norm its run's gradients were clipped to. In the fourth, a network's part says a window that strides
    /// otherwise along one axis than another, is dilated, rounds its places up or states its border at each end. In the
    /// fifth, a part says something 0.10.0 adds: a layer without a bias, a layer held still,
    /// a say in how a layer starts, a penalty or a bound on a layer's numbers, a border that mirrors, repeats or wraps, and,
    /// in the training part, an optimizer's or a schedule's further settings and the options of a run that steps once every
    /// so many batches, clips each value or keeps an average of the weights. In the sixth, the training part of a run says its
    /// epochs were judged by the average of its weights, and a network's part that its loss softens the labels it compares. A
    /// part is written as the oldest version that says what it holds: a network's part, and the training part of a run whose
    /// gradients were never clipped, as the second, which 0.8.0 reads; the training part of a clipped run as the third, which
    /// 0.8.0 refuses by its number; a part whose layers, optimizer or schedule say more than the fourth could, as the fifth,
    /// which 0.9.0 refuses by its number rather than by a key it does not know; and one that says more than the fifth could,
    /// as the sixth, which 0.10.0 refuses by its number. A part of the first, which 0.4.0 wrote, is read as it was written and
    /// says nothing of them, every window's padding a number. In the seventh, a parameter says a share of the run's rate its
    /// numbers move at, and the part is the first that 0.12.0 refuses by its number; the training part is not raised by it. In the
    /// tenth, the training part of a run that watched a number other than the validation loss says what judged its epochs and
    /// the number each was judged by.
    /// </remarks>
    public const int Version = TenthVersion;

    /// <summary>
    /// The version 0.4.0 wrote, whose training part records neither the batch size nor the early stopping of its run: the one
    /// a part may hold neither in, and the one a checkpoint that records neither is written again with.
    /// </summary>
    internal const int FirstVersion = 1;

    /// <summary>The version a network's part is written as, and the training part of a run whose gradients were never clipped.</summary>
    internal const int SecondVersion = 2;

    /// <summary>The version the training part of a run whose gradients were clipped is written as, which says the norm they were clipped to.</summary>
    internal const int ThirdVersion = 3;

    /// <summary>
    /// The version a network's part is written as once a layer in it says something an older library could not read: a
    /// window that strides otherwise along one axis than along another, a dilated window, one that rounds its places up, or
    /// one whose border is stated at each end of each axis.
    /// </summary>
    internal const int FourthVersion = 4;

    /// <summary>
    /// The version a part is written as once a layer, an optimizer, a schedule or a run in it says something a library that reads
    /// up to the fourth could not: the first version that cannot be read by 0.9.0, which says which version wrote the part
    /// rather than which key it does not know.
    /// </summary>
    internal const int FifthVersion = 5;

    /// <summary>
    /// The version a part is written as once it says something a library that reads up to the fifth could not: the first
    /// version 0.10.0 refuses by its number.
    /// </summary>
    internal const int SixthVersion = 6;

    /// <summary>
    /// The version a network's part is written as once a parameter in it says a share of the run's rate: the first version 0.12.0
    /// refuses by its number rather than by the key it does not know.
    /// </summary>
    internal const int SeventhVersion = 7;

    /// <summary>
    /// The version a part is written as once a schedule in it follows the training loss: the first version 0.13.0 refuses by its
    /// number rather than by the kind it does not know.
    /// </summary>
    internal const int EighthVersion = 8;

    /// <summary>
    /// The version a training part is written as once it says what 0.14.0 could not: the width an engine kept its work in, the loss
    /// scale a run trained under, a step skipped for a gradient that was not a number. 0.14.0 refuses it by its number.
    /// </summary>
    internal const int NinthVersion = 9;

    /// <summary>
    /// The version a training part is written as once its run watched a number other than the validation loss: the number every epoch
    /// was judged by, and what judged it. 0.19.0 refuses it by its number.
    /// </summary>
    internal const int TenthVersion = 10;

    /// <summary>The key a file that holds several networks keeps them in, as a list.</summary>
    public const string NetworksKey = "networks";

    internal const string KindKey = "kind";
    internal const string PackageKey = "package";
    internal const string VersionKey = "version";
    internal const string LayersKey = "layers";
    internal const string ParametersKey = "parameters";
    internal const string StateKey = "state";
    internal const string LossKey = "loss";
    internal const string ShapeKey = "shape";
    internal const string ValuesKey = "values";
    internal const string SeedKey = "seed";
    internal const string OptimizerKey = "optimizer";
    internal const string ScheduleKey = "schedule";
    internal const string MemoryKey = "memory";
    internal const string StepsKey = "steps";
    internal const string TensorsKey = "tensors";
    internal const string JudgementKey = "judgement";
    internal const string HistoryKey = "history";
    internal const string WaitKey = "wait";
    internal const string BestKey = "best";
    internal const string BestEpochKey = "bestEpoch";
    internal const string StopsKey = "stops";
    internal const string BestSlotsKey = "bestSlots";
    internal const string NumberKey = "number";
    internal const string EpochLossKey = "loss";
    internal const string ValidationLossKey = "validationLoss";
    internal const string LearningRateKey = "learningRate";
    internal const string TrainedOnKey = "trainedOn";
    internal const string FeaturesKey = "features";
    internal const string AnswersKey = "answers";
    internal const string OutputKey = "output";
    internal const string TrainedBehindKey = "trainedBehind";
    internal const string EpochKey = "epoch";
    internal const string UnvariedKey = "unvaried";
    internal const string BatchSizeKey = "batchSize";
    internal const string EarlyStoppingKey = "earlyStopping";
    internal const string PatienceKey = "patience";
    internal const string MinDeltaKey = "minDelta";
    internal const string RestoreBestKey = "restoreBest";
    internal const string ClipNormKey = "clipNorm";
    internal const string ClipValueKey = "clipValue";
    internal const string StepEveryKey = "stepEvery";
    internal const string AverageKey = "average";
    internal const string AveragedKey = "averaged";
    internal const string JudgedByAverageKey = "judgedByAverage";
    internal const string WatchKey = "watch";
    internal const string WatchedKey = "watched";
    internal const string LearnsKey = "learns";
    internal const string L1Key = "l1";
    internal const string L2Key = "l2";
    internal const string MaxNormKey = "maxNorm";
    internal const string RateShareKey = "rateShare";
    internal const string EngineKey = "engine";
    internal const string NameKey = "name";
    internal const string DeviceKey = "device";
    internal const string PrecisionKey = "precision";
    internal const string LossScaleKey = "lossScale";
    internal const string SkippedKey = "skipped";
    internal const string ScaleKey = "scale";
    internal const string CleanKey = "clean";
    internal const string InitialKey = "initial";
    internal const string GrowthKey = "growth";
    internal const string IntervalKey = "interval";
    internal const string BackoffKey = "backoff";

    private static readonly string[] NetworkKeys = [VersionKey, LayersKey, ParametersKey, StateKey, LossKey, TrainedOnKey];

    private static readonly string[] TrainingKeys =
        [VersionKey, SeedKey, BatchSizeKey, EarlyStoppingKey, .. RunOption.All.Select(option => option.Key), LossScaleKey, EngineKey, OptimizerKey, ScheduleKey, MemoryKey, AveragedKey, JudgementKey, HistoryKey];
    private static readonly Assembly OwnAssembly = typeof(NetworkDocument).Assembly;

    /// <summary>Writes a network and its loss as one object, and what it was trained on when that is said.</summary>
    /// <param name="writer">The writer, where the object goes: after the key it stands under, say.</param>
    /// <param name="network">The network: a stack, or a network written as code that is registered under a kind.</param>
    /// <param name="loss">What it was trained to bring down, whose output activation a prediction goes through.</param>
    /// <param name="trainedOn">What it was trained on, written beside it for whatever serves it to check; nothing, unless said.</param>
    /// <exception cref="InvalidOperationException">
    /// A layer is of no kind that can be written, or a slot holds a value that is not a finite number; or what it was
    /// trained on says a feature held one value on every training row that is no feature of it, or a value that is not a
    /// finite number.
    /// </exception>
    public static void WriteNetwork(Utf8JsonWriter writer, Network network, Loss loss, TrainedOn? trainedOn = null)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(network);
        ArgumentNullException.ThrowIfNull(loss);

        var slots = network.Slots().ToArray();

        // The oldest version that says everything in it: the second, which 0.8.0 reads, unless a layer says more.
        writer.WriteStartObject();
        writer.WriteNumber(VersionKey, VersionOf(network, loss));
        writer.WritePropertyName(LayersKey);
        WriteKind(writer, network);
        WriteSlots(writer, slots, slots.ToDictionary(named => named.Path, named => named.Slot.Value), rules: true);
        writer.WritePropertyName(LossKey);
        WriteKind(writer, loss);

        if (trainedOn is not null)
        {
            WriteTrainedOn(writer, trainedOn);
        }

        writer.WriteEndObject();
    }

    /// <summary>Writes what a run needs to go on from a checkpoint, as one object: the network's own part is written beside it.</summary>
    /// <param name="writer">The writer, where the object goes.</param>
    /// <param name="compiled">The network being trained, with its optimizer and its schedule.</param>
    /// <param name="checkpoint">The checkpoint.</param>
    /// <exception cref="InvalidOperationException">
    /// The network has moved on since the checkpoint was taken, so the network written beside it would not be the one the
    /// checkpoint goes on from; or a value is not a finite number.
    /// </exception>
    /// <remarks>
    /// Beside the seed it records the batch size and the early stopping the run went under — its patience, its least fall
    /// that counts and whether it restores the best, or null for a run that had none — the norm its gradients were clipped to,
    /// for a run whose were, and the engine it was on, by its name and, where the engine names them, its version and its
    /// device: what a run going on from it is handed again or refused. The part is written as the third version where it says
    /// a clip and as the second otherwise. A checkpoint that records none of them, read from a file 0.4.0 wrote, is written
    /// as that version wrote it, still saying nothing of them, rather than with values nobody recorded.
    /// </remarks>
    public static void WriteTraining(Utf8JsonWriter writer, CompiledNetwork compiled, Checkpoint checkpoint)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(compiled);
        ArgumentNullException.ThrowIfNull(checkpoint);

        var state = checkpoint.State;
        var slots = compiled.Network.Slots().ToArray();

        if (slots.Any(named => !state.Slots.TryGetValue(named.Path, out var kept) || !ReferenceEquals(kept, named.Slot.Value)))
        {
            throw new InvalidOperationException(
                "A checkpoint is written beside its network as the network stood when the checkpoint was taken, and this network has moved on since.");
        }

        writer.WriteStartObject();
        writer.WriteNumber(VersionKey, TrainingVersionOf(compiled, state));
        writer.WriteNumber(SeedKey, state.Seed);

        if (state.Pace is { } pace)
        {
            WritePace(writer, pace);
        }

        if (state.Pace?.LossScale is { } scale && state.Scaler is { } scaler)
        {
            WriteLossScale(writer, scale, scaler);
        }

        if (state.Engine is { } engine)
        {
            WriteEngine(writer, engine);
        }

        writer.WritePropertyName(OptimizerKey);
        WriteKind(writer, compiled.Optimizer);
        writer.WritePropertyName(ScheduleKey);
        WriteKind(writer, compiled.Schedule);
        writer.WriteStartObject(MemoryKey);

        foreach (var (path, memory) in state.Memory)
        {
            writer.WriteStartObject(path);
            writer.WriteNumber(StepsKey, memory.Steps);
            writer.WriteStartObject(TensorsKey);

            foreach (var (name, tensor) in memory.Tensors)
            {
                WriteTensor(writer, name, tensor, $"{path} {name}");
            }

            writer.WriteEndObject();
            writer.WriteEndObject();
        }

        writer.WriteEndObject();

        // What the run averaged, by the path of each parameter: written only where the pace says it kept an average.
        if (state.Averaged is { } averaged)
        {
            writer.WriteStartObject(AveragedKey);

            foreach (var (path, tensor) in averaged)
            {
                WriteTensor(writer, path, tensor, $"{path} average");
            }

            writer.WriteEndObject();
        }

        if (state.Judgement is { } judgement)
        {
            WriteJudgement(writer, judgement, slots);
        }

        writer.WriteStartArray(HistoryKey);

        foreach (var epoch in state.History)
        {
            writer.WriteStartObject();
            writer.WriteNumber(NumberKey, epoch.Number);
            writer.WriteNumber(EpochLossKey, epoch.Loss);

            if (epoch.ValidationLoss is { } validation)
            {
                writer.WriteNumber(ValidationLossKey, validation);
            }

            writer.WriteNumber(LearningRateKey, epoch.LearningRate);

            if (epoch.Skipped > 0)
            {
                writer.WriteNumber(SkippedKey, epoch.Skipped);
            }

            if (epoch.Watched != epoch.ValidationLoss)
            {
                writer.WriteNumber(WatchedKey, epoch.Watched!.Value);
            }

            writer.WriteEndObject();
        }

        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    /// <summary>Reads a network and its loss from the object under a key at the top of a file.</summary>
    /// <param name="json">The whole file.</param>
    /// <param name="property">The key the network stands under.</param>
    /// <param name="catalog">The kinds the network may be made of.</param>
    /// <returns>The network, every slot holding the numbers written, and its loss.</returns>
    /// <exception cref="NetworkFileException">Anything in the network's part is wrong: every fault, at its line and column in the file.</exception>
    public static SavedNetwork ReadNetwork(string json, string property, NetworkCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(property);
        ArgumentNullException.ThrowIfNull(catalog);

        var text = TextOf(json);
        using var document = text.Parsed();

        return NetworkIn(ReaderOf(document.RootElement, property, text, NetworkKeys), text, catalog);
    }

    /// <summary>Reads every network and its loss from the objects of the list under a key at the top of a file, the text read once for all.</summary>
    /// <param name="json">The whole file.</param>
    /// <param name="property">The key the list stands under.</param>
    /// <param name="catalog">The kinds the networks may be made of.</param>
    /// <returns>The networks in the order of the list, every slot holding the numbers written, each with its loss.</returns>
    /// <exception cref="NetworkFileException">Anything in the list is wrong: the faults of the first network that has any, at their line and column in the file.</exception>
    public static IReadOnlyList<SavedNetwork> ReadNetworks(string json, string property, NetworkCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(property);
        ArgumentNullException.ThrowIfNull(catalog);

        var text = TextOf(json);
        using var document = text.Parsed();

        if (document.RootElement.Member(property) is not { ValueKind: JsonValueKind.Array } list)
        {
            text.Fault([property], $"This file holds no list under '{property}'.");

            throw text.Refused();
        }

        var saved = new List<SavedNetwork>();

        foreach (var element in list.EnumerateArray())
        {
            var place = saved.Count.ToString(CultureInfo.InvariantCulture);

            saved.Add(NetworkIn(ReaderAt(element, [property, place], text, NetworkKeys), text, catalog));
        }

        return saved;
    }

    /// <summary>
    /// Reads a checkpoint from a file that holds its network and what its run needs to go on under two keys at its top, the
    /// text read once for both.
    /// </summary>
    /// <param name="json">The whole file.</param>
    /// <param name="network">The key the network stands under.</param>
    /// <param name="training">The key the training part stands under.</param>
    /// <param name="catalog">The kinds the network, the optimizer and the schedule may be.</param>
    /// <returns>
    /// The network as the checkpoint left it, with its loss and what it was trained on, and the run to go on from it: as
    /// <see cref="ReadNetwork"/> and <see cref="ReadTraining"/> read them.
    /// </returns>
    /// <exception cref="NetworkFileException">
    /// Anything in the network's part is wrong, or — the network read — anything in the training part: every fault, at its
    /// line and column in the file, in the words each part's own door refuses it with.
    /// </exception>
    /// <remarks>
    /// Reading the two parts through their own doors reads the text twice. A checkpoint holds, beside every parameter, what
    /// the optimizer remembers of it, and the best epoch's slots when its run keeps them; read once, a checkpoint of four
    /// million parameters under Adam allocates, beside its own copy of the text, the numbers it holds and little else.
    /// </remarks>
    public static SavedCheckpoint ReadCheckpoint(string json, string network, string training, NetworkCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentNullException.ThrowIfNull(training);
        ArgumentNullException.ThrowIfNull(catalog);

        var text = TextOf(json);
        using var document = text.Parsed();
        var saved = NetworkIn(ReaderOf(document.RootElement, network, text, NetworkKeys), text, catalog);

        return new SavedCheckpoint(saved, TrainingIn(ReaderOf(document.RootElement, training, text, TrainingKeys), text, catalog, saved));
    }

    // The text of a file, surveyed for the network's parts: a tensor's values read where they stand.
    private static NetworkText TextOf(string json) => new(json, PartReader.ReadsApart);

    // The network and its loss a reader of a network's part reads; refused when anything in that part is wrong.
    private static SavedNetwork NetworkIn(PartReader reader, NetworkText text, NetworkCatalog catalog)
    {
        var rebuilding = new Rebuilding(catalog, text);
        var network = reader.NetworkOf(rebuilding);
        var loss = reader.Rebuilt<Loss>(LossKey, NetworkCatalog.Role.Loss, rebuilding, "loss");

        var trainedOn = reader.TrainedOnOf();

        if (network is not null)
        {
            reader.Load(network);
        }

        text.ThrowIfFaulty();

        return new SavedNetwork(network!, loss!) { TrainedOn = trainedOn };
    }

    /// <summary>Reads what a run needs to go on from a checkpoint, from the object under a key at the top of a file.</summary>
    /// <param name="json">The whole file.</param>
    /// <param name="property">The key the training part stands under.</param>
    /// <param name="catalog">The kinds the optimizer and the schedule may be.</param>
    /// <param name="network">The network read from the same file, as the checkpoint left it.</param>
    /// <returns>
    /// The network compiled with the optimizer and schedule written — the optimizer remembering what the checkpoint says it
    /// did of each parameter — and the checkpoint to go on from, holding a run that goes on from it to the seed, the batch
    /// size, the early stopping and the engine it records.
    /// </returns>
    /// <exception cref="NetworkFileException">Anything in the training part is wrong: every fault, at its line and column in the file.</exception>
    /// <remarks>
    /// A training part records the batch size and the early stopping its run went under, and one that holds only one of them,
    /// or — from the second version — neither, is refused where it stands. A part of the first version, which 0.4.0 wrote, may
    /// hold neither: its checkpoint says nothing of them, and goes on under whatever it is handed. The norm its run's gradients
    /// were clipped to is read from a part of the third version, and refused in one of an earlier, which cannot say it; a part
    /// of the second or third that names none says they were never clipped. The engine its run was on is read where the part
    /// names one; a part that names none, as none 0.4.0 wrote does, says nothing of it, and its checkpoint goes on on whatever
    /// engine it is handed.
    /// </remarks>
    public static ResumedRun ReadTraining(string json, string property, NetworkCatalog catalog, SavedNetwork network)
    {
        ArgumentNullException.ThrowIfNull(property);
        ArgumentNullException.ThrowIfNull(catalog);
        ArgumentNullException.ThrowIfNull(network.Network);

        var text = TextOf(json);
        using var document = text.Parsed();

        return TrainingIn(ReaderOf(document.RootElement, property, text, TrainingKeys), text, catalog, network);
    }

    // What a run needs to go on, as a reader of a training part reads it beside the network read from the same file;
    // refused when anything in that part is wrong.
    private static ResumedRun TrainingIn(PartReader reader, NetworkText text, NetworkCatalog catalog, SavedNetwork network)
    {
        var rebuilding = new Rebuilding(catalog, text);
        var optimizer = reader.Rebuilt<Optimizer>(OptimizerKey, NetworkCatalog.Role.Optimizer, rebuilding, "optimizer");
        var schedule = reader.Rebuilt<LearningRateSchedule>(ScheduleKey, NetworkCatalog.Role.Schedule, rebuilding, "learning-rate schedule");
        var slots = network.Network.Slots().ToDictionary(named => named.Path, named => named.Slot);
        var (seed, pace, engine) = reader.MadeWith();
        var memory = reader.MemoryOf(slots);
        var averaged = reader.AveragedOf(slots, pace);
        var history = reader.HistoryOf();
        var scaler = reader.ScalerOf();
        var judgement = reader.JudgementOf(network.Network, history?.Count);

        if (optimizer is not null)
        {
            reader.Recall(optimizer, slots, memory);
        }

        text.ThrowIfFaulty();

        // Compiled as it was written: a file keeps the loss its network was compiled with, 0.4.0's pairs included.
        var compiled = new CompiledNetwork(network.Network, optimizer!, network.Loss, schedule);
        var resumable = new Resumable(seed, history!, slots.ToDictionary(named => named.Key, named => named.Value.Value), memory)
        {
            Held = [.. slots.Where(each => each.Value is Parameter { Learns: false }).Select(each => each.Key).Order(StringComparer.Ordinal)],
            RateShares = CompiledNetwork.Shared(network.Network),
            Judgement = judgement,
            Pace = pace,
            Engine = engine,
            Averaged = averaged,
            Scaler = scaler,
        };

        return new ResumedRun(compiled, new Checkpoint(resumable));
    }

    /// <summary>
    /// The oldest version of a network's part that says everything it holds: the largest the network, every layer below it and
    /// the loss it is written with name.
    /// </summary>
    /// <remarks>
    /// A loss is written into the network's part, so a setting of a loss that an older library could not read raises the part
    /// the way a layer's does: a cross-entropy whose labels are softened names the sixth, and one whose labels are not says
    /// nothing, so the part is written as it was written before.
    /// </remarks>
    internal static int VersionOf(Network network, Loss loss) => Math.Max(VersionOf(network), NeededBy(loss));

    /// <summary>
    /// The oldest version of a network's part that says everything the network holds: the largest the network itself and
    /// every layer below it names.
    /// </summary>
    /// <remarks>
    /// A layer says the version it needs per instance, so a network of layers that could all be written before this release
    /// is written as it was written then, byte for byte, and one holding a single dilated window names the version that
    /// reads it. The walk is the one every slot's path is made from, so a layer held by a layer is reached.
    /// </remarks>
    internal static int VersionOf(Network network) =>
        Math.Max(
            network.HeldLayers()
                .Select(held => held.Layer)
                .Prepend(network)
                .Max(layer => layer is ISaved saved ? saved.FileVersion : SecondVersion),
            network.Parameters().Any(parameter => parameter.Rules.RateShare is not null) ? PartSince.RateShare.From
                : network.Parameters().Any(parameter => !parameter.Rules.IsDefault) ? PartSince.Rules.From : 0);

    /// <summary>
    /// The oldest version of a training part that says everything the run holds: what it records of the pace the run went at —
    /// nothing, for a checkpoint 0.4.0 wrote, the second, or the third once it clipped — or the version its optimizer or its
    /// schedule names for itself, whichever is the larger.
    /// </summary>
    /// <remarks>
    /// An optimizer or a schedule that says nothing an older library could not read names the second, which raises nothing: a
    /// run whose pace is unrecorded stays the first, and a run that clipped stays the third, as they were written before. A
    /// run whose epochs were judged by the average of its weights is the sixth.
    /// </remarks>
    internal static int TrainingVersionOf(CompiledNetwork compiled, Resumable state) =>
        Math.Max(
            state.Pace is { } recorded ? PaceVersionOf(recorded) : FirstVersion,
            Math.Max(Math.Max(NeededBy(compiled.Optimizer), NeededBy(compiled.Schedule)), BeyondPaceVersionOf(state)));

    // The oldest version that says what a run recorded of its pace: the second, and the later one of each option it says.
    internal static int PaceVersionOf(Pace pace) =>
        RunOption.All.Where(option => pace.Said.ContainsKey(option.Key)).Aggregate(SecondVersion, (version, option) => Math.Max(version, option.Since.From));

    // The oldest version that says what a run says of its engine and its steps beyond the pace: the width its engine kept its work
    // in, a loss scale, a step skipped — what 0.14.0 could not.
    private static int BeyondPaceVersionOf(Resumable state) =>
        new[]
        {
            state.Engine is { Precision: not null } ? PartSince.EnginePrecision.From : 0,
            state.Pace is { LossScale: not null } ? PartSince.LossScale.From : 0,
            state.History.Any(epoch => epoch.Skipped > 0) ? PartSince.Skipped.From : 0,
        }.Max();

    // The version a kind needs of the part it is written into when it says more than the second could; nothing otherwise.
    private static int NeededBy(object thing) => thing is ISaved { FileVersion: > SecondVersion } saved ? saved.FileVersion : 0;

    /// <summary>Writes a kind as an object: its name, the package it comes from when not this one, and its settings.</summary>
    /// <exception cref="InvalidOperationException">It is of no kind a file can name.</exception>
    internal static void WriteKind(Utf8JsonWriter writer, object thing)
    {
        if (thing is not ISaved saved)
        {
            throw new InvalidOperationException(
                $"A {thing.GetType().Name} cannot be written: a kind a network file names implements ISaved<T>, and is registered with the catalog that reads it.");
        }

        writer.WriteStartObject();
        writer.WriteString(KindKey, saved.Kind);

        if (thing.GetType().Assembly != OwnAssembly)
        {
            writer.WriteString(PackageKey, thing.GetType().Assembly.GetName().Name);
        }

        saved.WriteSettings(writer);
        writer.WriteEndObject();
    }

    // Every slot, the parameters under one key and the running statistics under the other, each by its path, holding the
    // value given for it.
    private static void WriteSlots(Utf8JsonWriter writer, NamedSlot[] slots, IReadOnlyDictionary<string, Tensor> values, bool rules = false)
    {
        foreach (var learns in (bool[])[true, false])
        {
            writer.WriteStartObject(learns ? ParametersKey : StateKey);

            foreach (var named in slots.Where(named => named.Slot is Parameter == learns))
            {
                WriteTensorStart(writer, named.Path, values[named.Path], named.Path);

                if (rules && named.Slot is Parameter parameter)
                {
                    WriteRules(writer, parameter.Rules);
                }

                writer.WriteEndObject();
            }

            writer.WriteEndObject();
        }
    }

    // A tensor written as its shape and its values, and left open for whatever else stands beside them.
    private static void WriteTensorStart(Utf8JsonWriter writer, string key, Tensor tensor, string saying)
    {
        foreach (var value in tensor.Values)
        {
            if (!float.IsFinite(value))
            {
                throw new InvalidOperationException(
                    string.Create(CultureInfo.InvariantCulture, $"'{saying}' holds {value}, which is not a finite number, and a file cannot hold one."));
            }
        }

        writer.WriteStartObject(key);
        writer.WriteStartArray(ShapeKey);

        foreach (var length in tensor.Shape.Axes)
        {
            writer.WriteNumberValue(length);
        }

        writer.WriteEndArray();
        writer.WriteStartArray(ValuesKey);

        foreach (var value in tensor.Values)
        {
            writer.WriteNumberValue(value);
        }

        writer.WriteEndArray();
    }

    private static void WriteTensor(Utf8JsonWriter writer, string key, Tensor tensor, string saying)
    {
        WriteTensorStart(writer, key, tensor, saying);
        writer.WriteEndObject();
    }

    // What the learning does to a parameter's numbers, written only where it says something: a file without it means a
    // parameter that learns as it always did.
    private static void WriteRules(Utf8JsonWriter writer, SlotRules rules)
    {
        if (rules.IsDefault)
        {
            return;
        }

        if (rules.Held)
        {
            writer.WriteBoolean(LearnsKey, false);
        }

        if (rules.L1 > 0)
        {
            writer.WriteNumber(L1Key, rules.L1);
        }

        if (rules.L2 > 0)
        {
            writer.WriteNumber(L2Key, rules.L2);
        }

        if (rules.MaxNorm is { } bound)
        {
            writer.WriteNumber(MaxNormKey, bound);
        }

        if (rules.RateShare is { } share)
        {
            writer.WriteNumber(RateShareKey, share);
        }
    }

    private static void WriteTrainedOn(Utf8JsonWriter writer, TrainedOn trainedOn)
    {
        var unvaried = trainedOn.Unvaried;

        if (unvaried is not null)
        {
            ThrowIfUnwritable(trainedOn.Features, unvaried);
        }

        writer.WriteStartObject(TrainedOnKey);
        WriteNames(writer, FeaturesKey, trainedOn.Features);
        WriteNames(writer, AnswersKey, trainedOn.Answers);
        writer.WriteString(OutputKey, trainedOn.Output);
        writer.WriteString(TrainedBehindKey, trainedOn.TrainedBehind);
        writer.WriteNumber(SeedKey, trainedOn.Seed);
        writer.WriteNumber(EpochKey, trainedOn.Epoch);

        // Written whenever it is said — that none held one value included — in the order the network takes the features: a
        // part without it is one that does not say.
        if (unvaried is not null)
        {
            writer.WriteStartObject(UnvariedKey);

            foreach (var feature in trainedOn.Features.Where(unvaried.ContainsKey))
            {
                writer.WriteNumber(feature, unvaried[feature]);
            }

            writer.WriteEndObject();
        }

        writer.WriteEndObject();
    }

    // A feature said to have held one value is one the network was trained on, and its value a finite number: what the file's
    // own reader would refuse is never written.
    private static void ThrowIfUnwritable(IReadOnlyList<string> features, IReadOnlyDictionary<string, double> unvaried)
    {
        foreach (var (feature, value) in unvaried)
        {
            if (!features.Contains(feature))
            {
                throw new InvalidOperationException(
                    $"'{feature}' is said to have held one value on every training row, and it is no feature the network was trained on.");
            }

            if (!double.IsFinite(value))
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"'{feature}' is said to have held {value} on every training row, which is not a finite number, and a file cannot hold one."));
            }
        }
    }

    private static void WriteNames(Utf8JsonWriter writer, string key, IReadOnlyList<string> names)
    {
        writer.WriteStartArray(key);

        foreach (var name in names)
        {
            writer.WriteStringValue(name);
        }

        writer.WriteEndArray();
    }

    // The batch size and the early stopping the run went under: its patience, its least fall that counts and whether it
    // restores the best — or null, which says the run had none, where a part without the key says nothing of it — and each
    // option it said, under its key, written only where it said it.
    private static void WritePace(Utf8JsonWriter writer, Pace pace)
    {
        writer.WriteNumber(BatchSizeKey, pace.BatchSize);

        if (pace.EarlyStopping is not { } stopping)
        {
            writer.WriteNull(EarlyStoppingKey);
        }
        else
        {
            writer.WriteStartObject(EarlyStoppingKey);
            writer.WriteNumber(PatienceKey, stopping.Patience);
            writer.WriteNumber(MinDeltaKey, stopping.MinDelta);
            writer.WriteBoolean(RestoreBestKey, stopping.RestoreBest);
            writer.WriteEndObject();
        }

        foreach (var option in RunOption.All)
        {
            if (pace.Said.TryGetValue(option.Key, out var said))
            {
                option.Write(writer, said);
            }
        }
    }

    // The loss scale a run went under — what it was told, and where the scale had got to — as one object.
    private static void WriteLossScale(Utf8JsonWriter writer, LossScale scale, ScalerState state)
    {
        writer.WriteStartObject(LossScaleKey);
        writer.WriteNumber(ScaleKey, state.Scale);
        writer.WriteNumber(CleanKey, state.Clean);
        writer.WriteNumber(InitialKey, scale.Initial);
        writer.WriteNumber(GrowthKey, scale.Growth);
        writer.WriteNumber(IntervalKey, scale.Interval);
        writer.WriteNumber(BackoffKey, scale.Backoff);
        writer.WriteEndObject();
    }

    // The engine the run was on, as it names itself: its name, and its version and its device where it names them.
    private static void WriteEngine(Utf8JsonWriter writer, Engine engine)
    {
        writer.WriteStartObject(EngineKey);
        writer.WriteString(NameKey, engine.Name);

        if (engine.Version is { } version)
        {
            writer.WriteString(VersionKey, version);
        }

        if (engine.Device is { } device)
        {
            writer.WriteString(DeviceKey, device);
        }

        if (engine.Precision is { } precision)
        {
            writer.WriteString(PrecisionKey, precision);
        }

        writer.WriteEndObject();
    }

    private static void WriteJudgement(Utf8JsonWriter writer, Judgement judgement, NamedSlot[] slots)
    {
        writer.WriteStartObject(JudgementKey);
        writer.WriteNumber(WaitKey, judgement.Wait);
        writer.WriteNumber(BestKey, judgement.Best);
        writer.WriteNumber(BestEpochKey, judgement.BestEpoch);
        writer.WriteBoolean(StopsKey, judgement.Stops);

        if (judgement.BestSlots is { } best)
        {
            writer.WriteStartObject(BestSlotsKey);
            WriteSlots(writer, slots, best);
            writer.WriteEndObject();
        }

        writer.WriteEndObject();
    }

    // The reader of the part of the file under its key: an object of a version this library reads, holding only the keys it
    // knows, read as a part of the version it names.
    private static PartReader ReaderOf(JsonElement root, string property, NetworkText text, string[] keys)
    {
        if (root.Member(property) is not { ValueKind: JsonValueKind.Object } part)
        {
            text.Fault([property], $"This file holds no object under '{property}'.");

            throw text.Refused();
        }

        return ReaderAt(part, [property], text, keys);
    }

    // The reader of a part that stands at a path in the file, named in a refusal by where it stands: an object of a version this
    // library reads, holding only the keys it knows, read as a part of the version it names.
    private static PartReader ReaderAt(JsonElement part, string[] path, NetworkText text, string[] keys)
    {
        // A part under a key at the top is the key; one in a list under it is the key and its place counted from one.
        var label = path.Length == 1 ? path[0] : string.Create(CultureInfo.InvariantCulture, $"{path[0]} {int.Parse(path[1], CultureInfo.InvariantCulture) + 1}");

        if (part.ValueKind != JsonValueKind.Object)
        {
            text.Fault(path, $"The '{label}' part is no object.");

            throw text.Refused();
        }

        if (part.Member(VersionKey)?.AsWhole() is not { } number || number < 1)
        {
            text.Fault([.. path, VersionKey], $"The '{label}' part names the whole number of the version it was written against, from 1, under '{VersionKey}'.");

            throw text.Refused();
        }

        if (number > Version)
        {
            text.Fault([.. path, VersionKey], string.Create(CultureInfo.InvariantCulture,
                $"The '{label}' part was written against version {number}, by a newer DeepSharp than this one, which reads up to version {Version}. Nothing in it is read: read it with that DeepSharp."));

            throw text.Refused();
        }

        foreach (var unknown in part.EnumerateObject().Select(each => each.Name).Where(name => !keys.Contains(name)))
        {
            text.Fault([.. path, unknown], $"The '{label}' part has no '{unknown.Quoted()}'. It holds: {string.Join(", ", keys)}.");
        }

        return new PartReader(text, path, part, number);
    }
}

/// <summary>A network read back from a file, with the loss it was trained to bring down.</summary>
/// <param name="Network">The network, every slot holding the numbers written.</param>
/// <param name="Loss">Its loss, whose output activation a prediction goes through.</param>
public readonly record struct SavedNetwork(Network Network, Loss Loss)
{
    /// <summary>What it was trained on, when the file says; nothing otherwise.</summary>
    public TrainedOn? TrainedOn { get; init; }
}

/// <summary>A run read back from a checkpoint: the network compiled as it was, and the checkpoint to go on from.</summary>
/// <param name="Compiled">The network with its optimizer, loss and schedule.</param>
/// <param name="Checkpoint">The checkpoint, handed to <see cref="FitOptions.ResumeFrom"/>.</param>
public readonly record struct ResumedRun(CompiledNetwork Compiled, Checkpoint Checkpoint);

/// <summary>A checkpoint read back from a file: its network as the checkpoint left it, and the run to go on from it.</summary>
/// <param name="Network">The network and its loss, with what it was trained on when the file says.</param>
/// <param name="Run">The same network compiled as it was, and the checkpoint to go on from.</param>
public readonly record struct SavedCheckpoint(SavedNetwork Network, ResumedRun Run);
