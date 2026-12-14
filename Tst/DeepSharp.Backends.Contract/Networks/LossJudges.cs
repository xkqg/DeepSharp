// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Tensors;

namespace DeepSharp.Tests.Backends.Contract;

/// <summary>
/// Judges an epoch by its validation loss counted the higher the better, turned round where it is told to: a judge whose
/// numbers a test knows without working anything out — the turned loss rises exactly where the loss falls.
/// </summary>
/// <param name="turned">Whether its number is the loss turned round.</param>
public sealed class HigherLoss(bool turned) : EpochJudge
{
    public override string Name => turned ? "the validation loss turned round" : "the validation loss, the higher the better";

    public override BetterWhen Direction => BetterWhen.Higher;

    public override double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend) => turned ? -loss : loss;
}

/// <summary>
/// Judges an epoch by its loss on the validation rows worked out again from what the network holds when it is asked: a judge
/// that sees which weights it was asked under.
/// </summary>
/// <param name="judgedBy">The loss it works out.</param>
internal sealed class LossWorkedOutAgain(Loss judgedBy) : EpochJudge
{
    public override string Name => "the loss worked out again";

    public override BetterWhen Direction => BetterWhen.Lower;

    public override double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend) =>
        judgedBy.Of(network.Network.Forward(rows.Features, Pass.Evaluation(backend)), rows.Answers, backend).Values[0];
}

/// <summary>Judges every epoch by a number that is none: what a run refuses to be judged by.</summary>
internal sealed class NotANumber : EpochJudge
{
    public override string Name => "nothing at all";

    public override BetterWhen Direction => BetterWhen.Lower;

    public override double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend) => double.NaN;
}
