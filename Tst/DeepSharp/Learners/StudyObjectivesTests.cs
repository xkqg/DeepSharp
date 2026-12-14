// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Learners.Networks;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// A study may judge a trial by more than one number, where no one trade-off alone chooses between candidates: an
/// <see cref="Study.Objectives"/> gives a vector instead of the one number a <see cref="Study.Score"/> or a
/// <see cref="Study.Judge"/> gives, and the trials that are not bettered on every one of them, by any other, are its
/// <see cref="EnsembleExtensions.ParetoFront"/>. It is refused beside anything else that would judge or stop a trial by a
/// number the objectives do not give.
/// </summary>
public class StudyObjectivesTests
{
    private static readonly SearchSpace Space = new([new LogRange("rate", 1e-3, 1e-1), new WholeRange("units", 2, 8)]);

    private static Study Studied(int trials = 4, Func<IReadOnlyList<TrainedNetwork>, IReadOnlyList<double>>? objectives = null, ISampler? sampler = null) =>
        new(Space, (candidate, network) => network
            .Dense(candidate.Whole("units")).Relu().Dense(1)
            .Adam(candidate.Number("rate"))
            .BinaryCrossEntropy()
            .Run(seed: 20260929, epochs: 2))
        {
            Sampler = sampler ?? new RandomSampler(11),
            Trials = trials,
            Objectives = objectives ?? (networks => [networks[0].Watched(), networks[0].Network.Parameters().Sum(parameter => (double)parameter.Value.Shape.Count)]),
        };

    private static Trial Finished(int number, IReadOnlyList<double> mean) => new(number, new Candidate([]), null!, []) { ObjectiveScores = [mean] };

    [Fact]
    public void AnObjectivesStudy_FillsEveryTrialsObjectiveScores_OneVectorPerDeal_AndLeavesScoresEmpty()
    {
        var result = Studied(trials: 3).Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken);

        Assert.All(result.Trials, trial =>
        {
            Assert.Empty(trial.Scores);
            Assert.Single(trial.ObjectiveScores);
            Assert.Equal(2, trial.ObjectiveScores[0].Count);
            Assert.True(trial.Finished);
        });
    }

    [Fact]
    public void TheBestOfAnObjectivesStudy_IsTheLexicographicMinimumOfTheMeanObjectiveVector_TheEarlierTrialOnATie()
    {
        var heard = new List<IReadOnlyList<double>>();
        var result = Studied(trials: 4, objectives: networks =>
        {
            var given = new double[][] { [0.5, 10.0], [0.2, 99.0], [0.2, 1.0], [0.9, 0.0] }[heard.Count];

            heard.Add(given);

            return given;
        }).Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken);

        // Trial 1's [0.2, 99.0] and trial 2's [0.2, 1.0] tie on the first value; the lexicographic rule looks at the second, and
        // trial 2 wins it outright — the earlier-trial tie-break is for a vector equal in every value, not merely its first.
        Assert.Equal(2, result.Best.Number);
    }

    [Fact]
    public void AnObjectivesStudyHandedItsEarlierTrials_WhoseBestIsAnEarlierOne_TrainsItAgain_AndVerifiesItsObjectiveVectorMatches()
    {
        var first = Studied(trials: 3).Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken);
        var resumed = Studied(trials: 3).Run(deal => StudyTests.Passengers(deal), first.Trials, TestContext.Current.CancellationToken);

        Assert.Equal(first.Best.Number, resumed.Best.Number);
        Assert.Equal(first.Best.ObjectiveScores, resumed.Best.ObjectiveScores);
    }

    [Fact]
    public void AnObjectivesStudyHandedItsEarlierTrials_WhoseBestTrainsAgainToAnotherObjectiveVector_IsRefused_NamingTheTrial()
    {
        var first = Studied(trials: 3).Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken);
        Trial[] altered = [.. first.Trials.Select(trial => trial.Number == first.Best.Number ? trial with { ObjectiveScores = [[trial.ObjectiveScores[0][0], 9001.0]] } : trial)];

        var refused = Assert.Throws<InvalidOperationException>(() => Studied(trials: 3).Run(deal => StudyTests.Passengers(deal), altered, TestContext.Current.CancellationToken));

        Assert.Contains($"trial {first.Best.Number}", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnObjectivesTrial_IsNotFinished_WhenAValueIsNotANumber()
    {
        var trial = Finished(0, [double.NaN, 1.0]);

        Assert.False(trial.Finished);
    }

    [Fact]
    public void VectorEquality_ComparesTwoVectorsByTheirNumbers_NeverByReference_AndHashesThemConsistently()
    {
        var equality = VectorEquality.Instance;
        IReadOnlyList<double> first = [1.0, 2.0];
        IReadOnlyList<double> again = [1.0, 2.0];
        IReadOnlyList<double> other = [1.0, 3.0];

        Assert.True(equality.Equals(null, null));
        Assert.False(equality.Equals(first, null));
        Assert.False(equality.Equals(null, first));
        Assert.True(equality.Equals(first, again));
        Assert.False(equality.Equals(first, other));
        Assert.Equal(equality.GetHashCode(first), equality.GetHashCode(again));
    }

    [Fact]
    public void AVerdictEqualToAnotherInEveryValue_IsNotBetterThanIt_EitherWay()
    {
        var one = new Verdict([1.0, 2.0]);
        var another = new Verdict([1.0, 2.0]);

        Assert.False(one.Better(another));
        Assert.False(another.Better(one));
    }

    [Fact]
    public void ParetoFront_HoldsTheTrialsNoOtherBettersOnEveryObjective_NeverOneAnotherDominates()
    {
        Trial[] trials =
        [
            Finished(0, [1.0, 5.0]), // dominated by trial 2: worse or equal on both, strictly worse on the first.
            Finished(1, [2.0, 1.0]), // on the front: lower on the second than every other trial.
            Finished(2, [0.5, 4.0]), // on the front: lower on the first than every other trial.
            Finished(3, [2.0, 6.0]), // dominated by trial 1 and trial 2 alike.
        ];
        var result = new StudyResult(trials, trials[1], []);

        var front = result.ParetoFront();

        Assert.Equal([1, 2], front.Select(trial => trial.Number));
    }

    [Fact]
    public void Top_OfAStudyWithObjectives_IsBestFirst_ByTheVerdictTheStudyChoseItsBestBy()
    {
        // Each trial declares a network of its own seed, so the declarations Top hands on say which trials they were.
        Trial Declaring(int number, IReadOnlyList<double> mean) =>
            Finished(number, mean) with { Declared = new NetworkDeclaration(Vocabularies.Torch).Dense(1).Adam(0.01).BinaryCrossEntropy().Run(seed: number + 1, epochs: 1).Step() };

        Trial[] trials = [Declaring(0, [0.5, 10.0]), Declaring(1, [0.2, 99.0]), Declaring(2, [0.2, 1.0]), Declaring(3, [0.9, 0.0])];
        var result = new StudyResult(trials, trials[2], []);

        var top = result.Top(3);

        Assert.Equal([trials[2].Declared!, trials[1].Declared!, trials[0].Declared!], top);
        Assert.Equal(result.Best.Declared, top[0]);
    }

    [Fact]
    public void AParetoFrontOfAStudyGivenNoObjectives_IsRefused_SayingToGiveItOne()
    {
        var ordinary = new Trial(0, new Candidate([]), null!, [0.5]);
        var result = new StudyResult([ordinary], ordinary, []);

        var refused = Assert.Throws<InvalidOperationException>(() => result.ParetoFront());

        Assert.Contains(nameof(Study.Objectives), refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnObjectivesStudy_IsRefusedBesideAScoreOfItsOwn()
    {
        var scored = new Study(Space, (candidate, network) => network.Dense(candidate.Whole("units")).Relu().Dense(1).Adam(candidate.Number("rate")).BinaryCrossEntropy().Run(seed: 1, epochs: 1))
        {
            Sampler = new RandomSampler(11),
            Trials = 1,
            Score = _ => 0,
            Objectives = networks => [networks[0].Watched(), 0],
        };

        var refused = Assert.Throws<InvalidOperationException>(() => scored.Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken));

        Assert.Contains(nameof(Study.Objectives), refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnObjectivesStudy_IsRefusedBesideAJudgeOfItsOwn()
    {
        var judged = new Study(Space, candidate => [
            new NetworkDeclaration(Vocabularies.Torch).Dense(2).Relu().Dense(1).Adam(candidate.Number("rate")).BinaryCrossEntropy().Run(seed: 1, epochs: 1).Step(),
        ])
        {
            Sampler = new RandomSampler(11),
            Trials = 1,
            Judge = networks => networks.Sum(network => network.Watched()),
            Objectives = networks => [networks[0].Watched(), 0],
        };

        var refused = Assert.Throws<InvalidOperationException>(() => judged.Run((candidate, deal) => [StudyTests.Passengers(deal)], TestContext.Current.CancellationToken));

        Assert.Contains(nameof(Study.Objectives), refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnObjectivesStudy_IsRefusedByAForestSampler_WhichLearnsFromTheOneNumberATrialIsJudgedBy()
    {
        var forested = Studied(trials: 2, sampler: new ForestSampler(11) { Startup = 1 });

        var refused = Assert.Throws<InvalidOperationException>(() => forested.Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken));

        Assert.Contains(nameof(Study.Objectives), refused.Message, StringComparison.Ordinal);
        Assert.Contains(nameof(ForestSampler), refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnObjectivesStudy_IsRefusedBesideAPruner()
    {
        var pruned = new Study(Space, (candidate, network) => network.Dense(candidate.Whole("units")).Relu().Dense(1).Adam(candidate.Number("rate")).BinaryCrossEntropy().Run(seed: 1, epochs: 1))
        {
            Sampler = new RandomSampler(11),
            Trials = 1,
            Objectives = networks => [networks[0].Watched(), 0],
            Pruner = _ => false,
        };

        var refused = Assert.Throws<InvalidOperationException>(() => pruned.Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken));

        Assert.Contains(nameof(Study.Pruner), refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnObjectivesStudy_IsRefusedBesideADealStopper()
    {
        var stopped = new Study(Space, (candidate, network) => network.Dense(candidate.Whole("units")).Relu().Dense(1).Adam(candidate.Number("rate")).BinaryCrossEntropy().Run(seed: 1, epochs: 1))
        {
            Sampler = new RandomSampler(11),
            Trials = 1,
            Objectives = networks => [networks[0].Watched(), 0],
            DealStopper = _ => false,
        };

        var refused = Assert.Throws<InvalidOperationException>(() => stopped.Run(deal => StudyTests.Passengers(deal), TestContext.Current.CancellationToken));

        Assert.Contains(nameof(Study.DealStopper), refused.Message, StringComparison.Ordinal);
    }
}
