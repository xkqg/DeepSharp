// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Learners.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// The deals of a study can be the folds of one pipeline: each deal is the pipeline with another slice of the rows as validation,
/// every candidate is judged by the mean of its validation loss over the folds, and the rows to be measured on are the same on every
/// one, which is what a study asks of its deals. What the folds measured is laid beside one another by the report, for any learner.
/// </summary>
public class StudyOverFoldsTests
{
    private const int Folds = 3;

    private static readonly SearchSpace Space = new([new LogRange("rate", 1e-3, 1e-1), new WholeRange("units", 2, 8)]);

    private static readonly LearnNetworkStep Member = Assert.IsType<LearnNetworkStep>(Fold(0).Declaration.Learner);

    private static Pipeline Fold(int deal) => Fold(new Fold(Folds, deal));

    // The passengers cut into folds, the slice the fold names as validation, dealt by the seed handed in; or read from a file handed
    // in, every passenger named by an id, so the deal ranks the rows by their ids alone.
    private static Pipeline Fold(Fold fold, int seed = 100, Part measured = Part.Validation, string? data = null) =>
        Pdd.Create()
            .ReadCsv(data ?? Repository.Data("titanic.csv"))
            .Declare(schema => (data is null ? schema : schema.Id("id", ColumnKind.Integer)).Integer("survived", "sibsp", "parch").Category("sex").Optional("age", ColumnKind.Number).Number("fare"))
            .SplitAtRandom(0.80, fold, seed, 7)
            .FillMissing("age", With.Median)
            .EncodeCategories()
            .Normalise("age", Scale.MidRange)
            .Normalise("fare", Scale.MidRange)
            .Normalise("sibsp", Scale.MidRange)
            .Normalise("parch", Scale.MidRange)
            .Target("survived")
            .Report(report => report.Measure(Metric.Accuracy).On(measured, Part.Test).As(Shown.Numbers))
            .WithTorch(network => network.Dense(4).Relu().Dense(1).Adam(0.01).BinaryCrossEntropy().Run(seed: 20260929, epochs: 3).StoppingAfter(9, Metric.Accuracy, restoreBest: false))
            .Build();

    private static TrainedEnsemble AcrossFolds(bool stoppedTogether, Func<Fold, Pipeline>? pipelineFor = null) =>
        TrainedEnsemble.AcrossFolds(
            pipelineFor ?? (fold => Fold(fold)),
            Folds,
            Member,
            new EnsembleOptions { StoppedTogether = stoppedTogether, Parallelism = Folds, Cancellation = TestContext.Current.CancellationToken });

    private static double Accuracy(PartMeasures part) => part.Values.Single(value => value.Metric == Metric.Accuracy).Value;

    private static float[] Weights(TrainedNetwork member) => [.. member.Network.Parameters().SelectMany(parameter => parameter.Value.Values.ToArray())];

    private static StudyResult Run() =>
        new Study(Space, (candidate, network) => network
            .Dense(candidate.Whole("units")).Relu().Dense(1)
            .Adam(candidate.Number("rate"))
            .BinaryCrossEntropy()
            .Run(seed: 20260929, epochs: 2))
        {
            Sampler = new RandomSampler(11),
            Trials = 2,
            Deals = Folds,
        }.Run(Fold, TestContext.Current.CancellationToken);

    [Fact]
    public void TheDealsOfAStudy_AreTheFoldsOfOnePipeline_EachCandidateScoredOnEveryFoldsValidationRows()
    {
        var result = Run();

        Assert.All(result.Trials, trial => Assert.Equal(Folds, trial.Scores.Count));
        Assert.Equal(Folds, result.Winner.Count);
        Assert.Equal(Folds, result.Best.Scores.Distinct().Count());
    }

    [Fact]
    public void TheNetworksTheStudyKeeps_AreMeasuredOnTheSameTestRows_AndLaidBesideOneAnotherByTheReport()
    {
        var result = Run();
        var across = MeasuresAcross.Of([.. result.Winner.Select(network => network.Measures!)]);
        var test = across.Parts.Single(part => part.Part == Part.Test);

        Assert.Equal(Folds, across.Folds);
        Assert.Single(test.Rows.Distinct());
        Assert.Equal(Folds, test.Values.Single(value => value.Metric == Metric.Accuracy).Values.Count);
        Assert.InRange(test.Values.Single(value => value.Metric == Metric.Accuracy).Mean, 0.5, 1.0);
    }
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFoldEnsemble_IsMeasuredOnTestAlike_AndValidationOutOfFold(bool stoppedTogether)
    {
        // Every fold sets the same test rows aside, so the ensemble is measured on them as on any rows its members set aside alike.
        // Each validation row is answered by the one member that held it out, so the ensemble's accuracy there is its members' own,
        // each weighed by its fold's rows. Stopped together, the epoch every member ends holding was judged by that very number.
        var ensemble = AcrossFolds(stoppedTogether);
        var measures = ensemble.Measures!;
        var validation = measures.Ensemble.Parts.Single(part => part.Part == Part.Validation);
        PartMeasures[] alone = [.. measures.Members.Select(member => member.Parts.Single(part => part.Part == Part.Validation))];

        Assert.Equal(Folds, ensemble.Members.Count);
        Assert.Equal(alone.Sum(part => part.Rows), validation.Rows);
        Assert.Equal(alone.Sum(part => part.Rows * Accuracy(part)) / validation.Rows, Accuracy(validation), 12);
        Assert.Single(measures.Members.Append(measures.Ensemble).Select(member => member.Parts.Single(part => part.Part == Part.Test).Rows).Distinct());

        if (stoppedTogether)
        {
            var history = ensemble.Members[0].History!;

            Assert.All(ensemble.Members, member => Assert.Equal(history.EpochHeld, member.History!.EpochHeld));
            Assert.Equal(Accuracy(validation), history.Epochs[history.EpochHeld].Watched!.Value, 12);
        }
    }

    [Fact]
    public void AFoldEnsemble_RefusesToMeasureTheTrainingRows_AndFoldsDealtApart()
    {
        Assert.Contains("'train'", Assert.Throws<InvalidOperationException>(() => AcrossFolds(false, fold => Fold(fold, measured: Part.Train))).Message, StringComparison.Ordinal);
        Assert.Contains("did not learn from it", Assert.Throws<InvalidOperationException>(() => AcrossFolds(false, fold => Fold(fold, seed: 100 + fold.Index))).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void FoldsStoppedTogether_LeaveAMemberUnmovedByTheAnswersOfTheRowsItHeldOut()
    {
        // Turning every death among the first fold's validation rows into a survival changes what every other member learns, and what
        // the folds are judged by together; the member that held those rows out never learned from them, so it ends holding the same
        // numbers.
        using var folder = new ScratchFolder("deepsharp-folds-");
        var (named, turned) = (folder.At("named.csv"), folder.At("turned.csv"));
        var lines = File.ReadAllLines(Repository.Data("titanic.csv")).Select((line, at) => (at == 0 ? "id" : $"{at}") + "," + line).ToArray();

        File.WriteAllLines(named, lines);

        var heldOut = Fold(new Fold(Folds, 0), data: named).RunFor(Member.Needs).ReadAtOf(Part.Validation).ToHashSet();

        File.WriteAllLines(turned, lines.Select((line, at) => at > 0 && heldOut.Contains(at - 1) ? line.Replace($"{at},0,", $"{at},1,", StringComparison.Ordinal) : line));

        var before = AcrossFolds(true, fold => Fold(fold, data: named));
        var after = AcrossFolds(true, fold => Fold(fold, data: turned));

        Assert.Equal(heldOut, after.Members[0].Prepared.ReadAtOf(Part.Validation).ToHashSet());
        Assert.Equal(Weights(before.Members[0]), Weights(after.Members[0]));
        Assert.NotEqual(Weights(before.Members[1]), Weights(after.Members[1]));
    }

    [Fact]
    public void AStudyOfModels_TrainsOneCandidateOnEveryFold_EachMemberAtItsFoldsPlace()
    {
        var study = new Study<double>(Space, deal => new Trained<double>(0, deal.Rows.ReadAtOf(Part.Validation).Count()));
        PreparedData[] folds = [.. Enumerable.Range(0, Folds).Select(at => Fold(at).RunFor(study.Needs))];
        var candidate = new Candidate([new Setting("rate", 0.01, null)]);

        static IReadOnlyList<double[]> Answer(double model, IReadOnlyList<double[]> features) => [.. features.Select(_ => new[] { model })];

        var ensemble = study.TrainEnsemble(candidate, folds, Answer);

        Assert.Equal(folds.Select(fold => (double)fold.ReadAtOf(Part.Validation).Count()), ensemble.Members);
        Assert.Equal(folds, ensemble.MembersPrepared);
        Assert.Contains("1 was given", Assert.Throws<ArgumentException>(() => study.TrainEnsemble(candidate, folds[..1], Answer)).Message, StringComparison.Ordinal);
        Assert.Contains("StoppedTogether", Assert.Throws<ArgumentException>(() => study.TrainEnsemble(candidate, folds, Answer, new EnsembleOptions { StoppedTogether = true })).Message, StringComparison.Ordinal);
    }
}
