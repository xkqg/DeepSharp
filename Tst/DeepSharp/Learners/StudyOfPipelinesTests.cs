// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Learners.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// A pipeline that depends on its candidate, and a trial of several networks judged together. A study handed one pipeline for each
/// deal prepares it once for each deal, as it always did; one handed a pipeline for each candidate and deal prepares it for every
/// trial, and holds what each prepares to the rows the first prepared were judged on, since scores are chosen between only where
/// the rows they were measured on are the same: rows known by the declared id and the answers where an id is declared, so a candidate
/// may bring columns of its own, and by the whole record they were read from otherwise. A trial of several networks is judged by
/// the one number a judge of the caller's gives for the networks the deal trained, so a model of two networks is chosen as the one
/// model it is.
/// </summary>
public class StudyOfPipelinesTests
{
    private static readonly SearchSpace Space = new([new LogRange("rate", 1e-3, 1e-1), new Choices("fill", ["median", "mean"])]);

    private static Pipeline Passengers(Candidate candidate, int deal, double validation = 0.15, int? testSeed = 7)
    {
        var declared = Pdd.Create()
            .ReadCsv(Repository.Data("titanic.csv"))
            .Declare(schema => schema.Integer("survived", "sibsp", "parch").Category("sex").Optional("age", ColumnKind.Number).Number("fare"));

        return (testSeed is { } locked ? declared.SplitAtRandom(0.70, validation, 100 + deal, locked) : declared.SplitAtRandom(0.70, validation, 100 + deal))
            .Prepared(candidate.Choice("fill") == "mean" ? With.Mean : With.Median)
            .Target("survived")
            .Build();
    }

    private static Study Studied(int trials = 4, int deals = 1, int parallelism = 1) =>
        new(Space, (candidate, network) => network
            .Dense(4).Relu().Dense(1)
            .Adam(candidate.Number("rate"))
            .BinaryCrossEntropy()
            .Run(seed: 20260929, epochs: 2))
        {
            Sampler = new RandomSampler(11),
            Trials = trials,
            Deals = deals,
            Parallelism = parallelism,
        };

    // The things a trial is made of, as the list the study asks for.
    private static IReadOnlyList<T> Listed<T>(params T[] these) => these;

    private static Study StudiedTogether(int trials = 3, int deals = 1, Func<IReadOnlyList<TrainedNetwork>, double>? judge = null) =>
        new(Space, candidate => Listed(
            new NetworkDeclaration(Vocabularies.Torch).Dense(4).Relu().Dense(1).Adam(candidate.Number("rate")).BinaryCrossEntropy().Run(seed: 1, epochs: 2).Step(),
            new NetworkDeclaration(Vocabularies.Torch).Dense(2).Relu().Dense(1).Adam(candidate.Number("rate")).BinaryCrossEntropy().Run(seed: 2, epochs: 2).Step()))
        {
            Sampler = new RandomSampler(11),
            Trials = trials,
            Deals = deals,
            Judge = judge ?? (networks => networks.Sum(network => network.ValidationLoss())),
        };

    // The trials of a study handed a pipeline for each candidate and deal, by either of the two faces: networks the study
    // declares from the candidate, or a model a function of the caller's trains, judged by the number it gives back.
    private static IReadOnlyList<Trial> Tried(bool byTheCaller, Func<Candidate, int, Pipeline> pipelineFor, int trials = 3, int deals = 1) =>
        byTheCaller
            ? new Study<double>(Space, deal => new Trained<double>(deal.Candidate.Number("rate"), deal.Rows.Batch(Part.Train).RowCount))
            {
                Sampler = new RandomSampler(11),
                Trials = trials,
                Deals = deals,
            }.Run(pipelineFor, TestContext.Current.CancellationToken).Trials
            : Studied(trials, deals).Run(pipelineFor, TestContext.Current.CancellationToken).Trials;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStudyHandedAPipelineForEachCandidate_PreparesItForEveryTrialAndDeal_EachCandidateTrainingOnTheRowsItsOwnPipelinePrepared(bool byTheCaller)
    {
        var prepared = new List<(string Fill, int Deal)>();
        var trials = Tried(
            byTheCaller,
            (candidate, deal) =>
            {
                prepared.Add((candidate.Choice("fill"), deal));

                return Passengers(candidate, deal);
            },
            trials: 4,
            deals: 2);

        Assert.Equal(8, prepared.Count);
        Assert.Equal(trials.SelectMany(trial => new[] { (trial.Candidate.Choice("fill"), 0), (trial.Candidate.Choice("fill"), 1) }), prepared);
        Assert.Contains(trials, trial => trial.Candidate.Choice("fill") == "mean");
        Assert.Contains(trials, trial => trial.Candidate.Choice("fill") == "median");
        Assert.All(trials, trial => Assert.Equal(2, trial.Scores.Count));
    }

    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(false, 4)]
    [InlineData(true, 4)]
    public void AStudyHandedAPipelineForEachCandidate_GoneOnFromItsEarlierTrials_IsTheStudyThatNeverStopped(bool byTheCaller, int parallelism)
    {
        Func<Candidate, int, Pipeline> pipelineFor = (candidate, deal) => Passengers(candidate, deal);
        var first = Tried(byTheCaller, pipelineFor, trials: 2);
        var whole = Tried(byTheCaller, pipelineFor, trials: 5);
        var resumed = byTheCaller
            ? new Study<double>(Space, deal => new Trained<double>(deal.Candidate.Number("rate"), deal.Rows.Batch(Part.Train).RowCount))
            {
                Sampler = new RandomSampler(11),
                Trials = 5,
                Parallelism = parallelism,
            }.Run(pipelineFor, first, TestContext.Current.CancellationToken).Trials
            : Studied(trials: 5, parallelism: parallelism).Run(pipelineFor, first, TestContext.Current.CancellationToken).Trials;

        Assert.Equal(whole.Select(trial => trial.Candidate), resumed.Select(trial => trial.Candidate));
        Assert.Equal(whole.Select(trial => trial.Scores), resumed.Select(trial => trial.Scores));
    }

    [Fact]
    public void TheStudyHandedOnePipelineForEachDeal_StillPreparesItOnceForEachDeal_WhateverTheTrials()
    {
        var runs = new List<int>();

        Studied(trials: 3, deals: 2).Run(
            deal =>
            {
                runs.Add(deal);

                return Passengers(new Candidate([new Setting("rate", 0.01, null), new Setting("fill", 0, "median")]), deal);
            },
            TestContext.Current.CancellationToken);

        Assert.Equal([0, 1], runs);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACandidatesPipelineThatMovesTheRowsItIsJudgedOn_IsRefused_NamingTheTrialAndTheDeal(bool byTheCaller)
    {
        var refused = Assert.Throws<InvalidOperationException>(() => Tried(
            byTheCaller,
            (candidate, deal) => Passengers(candidate, deal, validation: candidate.Number("rate") > 0.02 ? 0.25 : 0.15)));

        Assert.Contains("trial", refused.Message, StringComparison.Ordinal);
        Assert.Contains("validation", refused.Message, StringComparison.Ordinal);
    }

    // Every passenger as two deliveries of one id, both with the same answer; a candidate whose rate is above 0.02 changes what it
    // reads before the pipeline as said — a column of its own, a delivery fewer of every passenger, or every answer the other way —
    // and the id is declared, or not.
    private static Pipeline Delivered(Candidate candidate, int deal, string change)
    {
        var changed = candidate.Number("rate") > 0.02;
        var extra = changed && change.EndsWith("a column of its own", StringComparison.Ordinal);
        var rows = File.ReadLines(Repository.Data("titanic.csv")).Skip(1).Select(line => line.Split(','))
            .SelectMany((cells, passenger) => new[] { 1, 2 }.Select(delivery => new string?[]
            {
                $"{passenger}", $"{delivery}", changed && change.EndsWith("other answers", StringComparison.Ordinal) ? $"{1 - int.Parse(cells[0], CultureInfo.InvariantCulture)}" : cells[0],
                cells[2], cells[3] is "" ? null : cells[3], cells[4], cells[5], cells[6], $"{passenger % 7}",
            }))
            .Where(row => !(changed && change.EndsWith("a delivery fewer", StringComparison.Ordinal) && row[1] == "2"))
            .Select(row => (IReadOnlyList<string?>)(extra ? row : row[..^1]))
            .ToList();
        string[] names = ["id", "delivery", "survived", "sex", "age", "sibsp", "parch", "fare", "extra"];

        var scaled = Pdd.Create()
            .Read(new InMemoryRowSource(extra ? names : names[..^1], rows), "deliveries")
            .Declare(schema =>
            {
                _ = change.StartsWith("an id", StringComparison.Ordinal) ? schema.Id("id", ColumnKind.Integer) : schema;
                _ = schema.Integer("survived", "sibsp", "parch").Category("sex").Optional("age", ColumnKind.Number).Number("fare");
                _ = extra ? schema.Number("extra") : schema;
            })
            .SplitAtRandom(0.70, 0.15, 100 + deal, 7)
            .Prepared(With.Median);

        return (extra ? scaled.Normalise("extra", Scale.MidRange) : scaled).Target("survived").Build();
    }

    [Theory]
    [InlineData(false, "a test seed of its own", "testSeed")]
    [InlineData(true, "a test seed of its own", "testSeed")]
    [InlineData(false, "an id, and a column of its own", null)]
    [InlineData(true, "an id, and a column of its own", null)]
    [InlineData(false, "an id, and a delivery fewer", "measures on other test rows")]
    [InlineData(true, "an id, and a delivery fewer", "measures on other test rows")]
    [InlineData(false, "no id, and a column of its own", "byId")]
    [InlineData(true, "no id, and a column of its own", "byId")]
    [InlineData(false, "an id, and other answers", "measures on other test rows")]
    [InlineData(true, "an id, and other answers", "measures on other test rows")]
    public void ACandidatesPipeline_IsHeldToTheTestRowsOfTheFirst_ByItsIdAndAnswersWhereAnIdIsDeclared_ByTheWholeRecordOtherwise(bool byTheCaller, string change, string? refusal)
    {
        Func<Candidate, int, Pipeline> pipelineFor = change == "a test seed of its own"
            ? (candidate, deal) => Passengers(candidate, deal, testSeed: candidate.Number("rate") > 0.02 ? 8 : 7)
            : (candidate, deal) => Delivered(candidate, deal, change);

        if (refusal is null)
        {
            Assert.All(Tried(byTheCaller, pipelineFor), trial => Assert.True(double.IsFinite(trial.Score)));

            return;
        }

        var refused = Assert.Throws<InvalidOperationException>(() => Tried(byTheCaller, pipelineFor));

        Assert.Contains("measures on other test rows", refused.Message, StringComparison.Ordinal);
        Assert.Contains("trial", refused.Message, StringComparison.Ordinal);
        Assert.Contains(refusal, refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACandidatesPipelineThatDealsTheValidationRowsAnotherWay_ButKeepsTheTestRows_IsRefused_NamingTheTrialAndTheDeal(bool byTheCaller)
    {
        var refused = Assert.Throws<InvalidOperationException>(() => Tried(
            byTheCaller,
            (candidate, deal) => Passengers(candidate, deal + (candidate.Number("rate") > 0.02 ? 1 : 0))));

        Assert.Contains("sets other rows aside as validation", refused.Message, StringComparison.Ordinal);
        Assert.Contains("deal 0", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AListOfPipelinesThatIsNothing_OrHoldsNone_IsRefused_NamingTheTrialAndTheDeal()
    {
        var nothing = Assert.Throws<InvalidOperationException>(() => StudiedTogether(trials: 1).Run((candidate, deal) => default(IReadOnlyList<Pipeline>)!, TestContext.Current.CancellationToken));
        var hole = Assert.Throws<InvalidOperationException>(() => StudiedTogether(trials: 1).Run((candidate, deal) => Listed(Passengers(candidate, deal), null!), TestContext.Current.CancellationToken));

        Assert.Contains("deal 0", nothing.Message, StringComparison.Ordinal);
        Assert.Contains("deal 0", hole.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APipelineForACandidateThatIsNothing_IsRefused_NamingTheTrialAndTheDeal(bool byTheCaller)
    {
        var refused = Assert.Throws<InvalidOperationException>(() => Tried(byTheCaller, (candidate, deal) => null!, trials: 1));

        Assert.Contains("trial 0, deal 0", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ATrialOfSeveralNetworks_IsJudgedByTheOneNumberTheJudgeGivesForTheNetworksADealTrained_AndKeepsEveryOneOfThem()
    {
        var judged = new List<int>();
        var together = StudiedTogether(trials: 3, deals: 2, networks =>
        {
            judged.Add(networks.Count);

            return networks.Sum(network => network.ValidationLoss());
        });

        var result = together.Run((candidate, deal) => Listed(Passengers(candidate, deal), Passengers(candidate, deal)), TestContext.Current.CancellationToken);

        Assert.All(judged, count => Assert.Equal(2, count));
        Assert.Equal(6, judged.Count);
        Assert.All(result.Trials, trial => Assert.Equal(2, trial.Members.Count));
        Assert.Equal(result.Best.Members[0], result.Best.Declared);
        Assert.Equal(2, result.Members.Count);
        Assert.All(result.Members, deal => Assert.Equal(2, deal.Count));
        Assert.All(result.Best.Scores, score => Assert.True(double.IsFinite(score)));
    }

    [Fact]
    public void ACandidateThatDeclaresNoNetworks_OrNothing_IsRefused()
    {
        var none = new Study(Space, candidate => Listed<LearnNetworkStep>()) { Trials = 1 };
        var nothing = new Study(Space, candidate => (IReadOnlyList<LearnNetworkStep>)null!) { Trials = 1 };

        Assert.Contains("at least one network", Assert.Throws<InvalidOperationException>(
            () => none.Run((candidate, deal) => Listed(Passengers(candidate, deal)), TestContext.Current.CancellationToken)).Message, StringComparison.Ordinal);
        Assert.Contains("declared no networks", Assert.Throws<InvalidOperationException>(
            () => nothing.Run((candidate, deal) => Listed(Passengers(candidate, deal)), TestContext.Current.CancellationToken)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ATrialOfSeveralNetworks_NeedsAJudge_ForNoScoreOfOneNetworkSaysHowTheyDoTogether()
    {
        var study = new Study(Space, candidate => Listed(
            new NetworkDeclaration(Vocabularies.Torch).Dense(1).Adam(0.01).BinaryCrossEntropy().Run(1, 1).Step(),
            new NetworkDeclaration(Vocabularies.Torch).Dense(1).Adam(0.01).BinaryCrossEntropy().Run(2, 1).Step()))
        {
            Trials = 1,
        };

        Assert.Contains("Judge", Assert.Throws<InvalidOperationException>(
            () => study.Run((candidate, deal) => Listed(Passengers(candidate, deal), Passengers(candidate, deal)), TestContext.Current.CancellationToken)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AJudgeBesideAPrunerOrAScore_IsRefused_ForTheyWouldJudgeTheTrialByTwoNumbers()
    {
        var pruned = new Study(Space, candidate => Listed(new NetworkDeclaration(Vocabularies.Torch).Dense(1).Adam(0.01).BinaryCrossEntropy().Run(1, 1).Step()))
        {
            Judge = networks => 0,
            Pruner = _ => false,
        };
        var scored = new Study(Space, candidate => Listed(new NetworkDeclaration(Vocabularies.Torch).Dense(1).Adam(0.01).BinaryCrossEntropy().Run(1, 1).Step()))
        {
            Judge = networks => 0,
            Score = network => 0,
        };

        Assert.Throws<InvalidOperationException>(() => pruned.Run((candidate, deal) => Listed(Passengers(candidate, deal)), TestContext.Current.CancellationToken));
        Assert.Throws<InvalidOperationException>(() => scored.Run((candidate, deal) => Listed(Passengers(candidate, deal)), TestContext.Current.CancellationToken));
    }

    [Fact]
    public void ASeveralNetworkTrial_NeedsAsManyPipelinesAsItHasNetworks()
    {
        var refused = Assert.Throws<InvalidOperationException>(() => StudiedTogether(trials: 1).Run(
            (candidate, deal) => Listed(Passengers(candidate, deal)),
            TestContext.Current.CancellationToken));

        Assert.Contains("2", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AStudyOfSeveralNetworks_GoneOnFromItsEarlierTrials_IsTheStudyThatNeverStopped()
    {
        Func<Candidate, int, IReadOnlyList<Pipeline>> pipelines = (candidate, deal) => [Passengers(candidate, deal), Passengers(candidate, deal)];
        var first = StudiedTogether(trials: 2).Run(pipelines, TestContext.Current.CancellationToken);
        var whole = StudiedTogether(trials: 3).Run(pipelines, TestContext.Current.CancellationToken);
        var resumed = StudiedTogether(trials: 3).Run(pipelines, first.Trials, TestContext.Current.CancellationToken);

        Assert.Equal(whole.Trials.Select(trial => trial.Scores), resumed.Trials.Select(trial => trial.Scores));
        Assert.Equal(whole.Best.Number, resumed.Best.Number);
    }

    [Fact]
    public void TheBestFewOfAStudyOfSeveralNetworks_CannotBeTrainedAgainAsOneEnsemble()
    {
        var result = StudiedTogether(trials: 2).Run((candidate, deal) => [Passengers(candidate, deal), Passengers(candidate, deal)], TestContext.Current.CancellationToken);

        Assert.Throws<InvalidOperationException>(() => result.Top(1));
    }
}
