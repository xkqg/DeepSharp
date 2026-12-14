// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;

namespace DeepSharp.Tests.Networks;

/// <summary>
/// Several networks trained side by side and judged together: each member learns from its own rows exactly as a fit of it alone
/// would, whatever the parallelism, and a member that cannot be judged with the others is refused by its place.
/// </summary>
public class JointFitTests
{
    private const int Epochs = 3;

    private static LayerStack Network() => new(
        new Dense(WalkedRows.HiddenWeights(), WalkedRows.HiddenBias()), new Relu(), new Dense(WalkedRows.OutputWeights(), WalkedRows.OutputBias()));

    private static TrainingData Rows() => new(WalkedRows.Passengers(), WalkedRows.Survived());

    private static FitOptions Options(int seed) => new(seed) { Epochs = Epochs, BatchSize = 2 };

    private static JointMember Member(int seed) => new(Network().Compile(new Sgd(0.1), new BinaryCrossEntropy()), Rows(), Rows(), Options(seed));

    private static int[] Bits(CompiledNetwork compiled) =>
        [.. compiled.Network.Parameters().SelectMany(parameter => parameter.Value.Values.ToArray().Select(BitConverter.SingleToInt32Bits))];

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void EachMember_LearnsAsAFitOfItAlone_ToTheLastBit_HoweverManyStepAtOnce(int parallelism)
    {
        JointMember[] members = [Member(1), Member(2), Member(3)];
        var histories = new JointFit(members, new EarlyStopping { Patience = Epochs }) { Parallelism = parallelism }.Run();

        for (var at = 0; at < members.Length; at++)
        {
            var alone = Network().Compile(new Sgd(0.1), new BinaryCrossEntropy());
            var history = alone.Fit(Rows(), Rows(), Options(at + 1));

            Assert.Equal(Bits(alone), Bits(members[at].Network));
            Assert.Equal(history.Epochs.Select(epoch => epoch.Loss), histories[at].Epochs.Select(epoch => epoch.Loss));
            Assert.Equal(Epochs - 1, histories[at].EpochHeld);
        }
    }

    [Theory]
    [InlineData(0, "has no validation rows")]
    [InlineData(1, "says an early stopping of its own")]
    [InlineData(2, "keeps checkpoints")]
    [InlineData(3, "runs 4 epochs and member 1 runs 3")]
    public void AMemberThatCannotBeJudgedWithTheOthers_IsRefusedByItsPlace(int fault, string said)
    {
        var good = Member(1);
        var bad = fault switch
        {
            0 => good with { Validation = null! },
            1 => good with { Options = new FitOptions(1) { Epochs = Epochs, EarlyStopping = new EarlyStopping() } },
            2 => good with { Options = new FitOptions(1) { Epochs = Epochs, Checkpoints = new Checkpoints(_ => { }) } },
            _ => good with { Options = new FitOptions(1) { Epochs = Epochs + 1 } },
        };

        var refused = Assert.Throws<ArgumentException>(() => new JointFit([good, bad], new EarlyStopping()));

        Assert.StartsWith("Member 2 " + said, refused.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => new JointFit([], new EarlyStopping()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new JointFit([good], new EarlyStopping()) { Parallelism = 0 });
        Assert.Throws<ArgumentNullException>(() => new ValidationLossJudge().Judged(null!));

        // A member that fails its epoch fails the fit, once every member has ended the epoch.
        var stopped = good with { Options = new FitOptions(1) { Epochs = Epochs, Cancellation = new CancellationToken(canceled: true) } };

        Assert.Throws<OperationCanceledException>(() => new JointFit([Member(2), stopped], new EarlyStopping()) { Parallelism = 2 }.Run());
    }
}
