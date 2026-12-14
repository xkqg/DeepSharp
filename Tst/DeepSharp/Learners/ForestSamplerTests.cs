// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Learners.Networks;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// A forest sampler learns from the trials that finished where in the space to look next: trees grown on what each candidate
/// scored say where a lower score is likely, and the next candidate is the one expected to improve most on the best so far. It
/// is still a seeded search: the same seed and the same finished trials give the same candidate to the bit, and its first
/// trials are random search's own.
/// </summary>
public class ForestSamplerTests
{
    private static readonly SearchSpace Conditional = new(
    [
        new Choices("optimizer", ["adam", "sgd"]),
        new NumberRange("momentum", 0, 0.99) { OnlyWhen = new Chosen("optimizer", "sgd") },
        new LogRange("rate", 1e-4, 1e-1),
        new WholeRange("units", 2, 32),
    ]);

    private static readonly SearchSpace Bowl = new([new NumberRange("x", -1, 1), new NumberRange("y", -1, 1), new NumberRange("z", -1, 1)]);

    [Theory]
    [InlineData("curved", 4, 8)]
    [InlineData("curved", 4, 20)]
    [InlineData("alike", 4, 8)]
    public void TheSameSeedAndTheSameFinishedTrials_GiveTheSameCandidate_ToTheBit_ItsAbsentDimensionsIncluded(string scored, int startup, int trials)
    {
        var finished = Tried(Conditional, trials, scored == "alike" ? _ => 1 : Curved);
        var asked = new ForestSampler(5) { Startup = startup };

        _ = asked.Suggest(Conditional, trials, finished[..^2]);

        var first = new ForestSampler(5) { Startup = startup }.Suggest(Conditional, trials, finished);
        var again = asked.Suggest(Conditional, trials, finished);

        Assert.Equal(Bits(first), Bits(again));
        Assert.NotEqual(new RandomSampler(5).Suggest(Conditional, trials, finished), first);
        Conditional.Require(first);
    }

    [Fact]
    public void ItsFirstTrials_AreRandomSearchsOwn_UpToItsStartupCount_OrUntilTwoTrialsHaveFinished()
    {
        var finished = Tried(Conditional, 6, Curved);
        var forest = new ForestSampler(5) { Startup = 6 };

        Assert.All(Enumerable.Range(0, 6), trial => Assert.Equal(new RandomSampler(5).Suggest(Conditional, trial, finished[..trial]), forest.Suggest(Conditional, trial, finished[..trial])));
        Assert.Equal(new RandomSampler(5).Suggest(Conditional, 9, finished[..1]), new ForestSampler(5) { Startup = 0 }.Suggest(Conditional, 9, finished[..1]));
        Assert.True(((ISampler)forest).ReadsFinishedTrials);
        Assert.Equal(5, forest.Seed);
        Assert.Throws<ArgumentOutOfRangeException>(() => new ForestSampler(5) { Startup = -1 });
    }

    /// <summary>
    /// Measured over seeds 1 to 20, the first ten trials of each random search's own: the best height averaged 0.0673 for the
    /// forest and 0.1381 for random search at 40 trials, a margin of 0.0708, the forest lower on 17 seeds of 20; at 15 trials,
    /// five of them the forest's, it was 0.2082 against 0.1852, and at 30, 0.1166 against 0.1438.
    /// </summary>
    [Fact]
    public void OnAQuadraticBowl_TheForestReachesALowerBestThanRandomSearch_InTheSameNumberOfTrials()
    {
        const int Budget = 40;

        var forest = Enumerable.Range(1, 20).Average(seed => Lowest(new ForestSampler(seed), Budget));
        var random = Enumerable.Range(1, 20).Average(seed => Lowest(new RandomSampler(seed), Budget));

        Assert.True(forest < random * 2 / 3, $"forest {forest:R}, random {random:R}");
    }

    // A bowl whose floor stands off the middle of every axis.
    private static double Height(Candidate candidate) =>
        Square(candidate.Number("x") - 0.3) + Square(candidate.Number("y") + 0.2) + Square(candidate.Number("z") - 0.5);

    // A score that bends in every dimension of the conditional space, the momentum's only where it is there.
    private static double Curved(Candidate candidate) =>
        Square(Math.Log10(candidate.Number("rate")) + 2.5) + Square((candidate.Whole("units") - 12) / 10.0)
        + (candidate.Choice("optimizer") == "sgd" ? Square(candidate.Number("momentum") - 0.9) : 0.3);

    private static double Square(double value) => value * value;

    // The trials random search tries, each scored, the third stopped by a pruner and the fourth gone to no number.
    private static Trial[] Tried(SearchSpace space, int count, Func<Candidate, double> score) =>
    [
        .. Enumerable.Range(0, count).Select(trial => new RandomSampler(3).Suggest(space, trial, []) is var candidate && trial == 2
            ? new Trial(trial, candidate, null, []) { Pruned = true }
            : new Trial(trial, candidate, null, [trial == 3 ? double.NaN : score(candidate)])),
    ];

    private static double Lowest(ISampler sampler, int budget)
    {
        var finished = new List<Trial>();

        for (var trial = 0; trial < budget; trial++)
        {
            var candidate = sampler.Suggest(Bowl, trial, finished);

            finished.Add(new Trial(trial, candidate, null, [Height(candidate)]));
        }

        return finished.Min(trial => trial.Score);
    }

    private static string Bits(Candidate candidate) =>
        string.Join(" ", candidate.Settings.Select(setting => $"{setting.Name}={BitConverter.DoubleToInt64Bits(setting.Number)}:{setting.Choice}"));
}
