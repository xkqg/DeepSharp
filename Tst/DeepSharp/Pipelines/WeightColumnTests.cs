// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Pipelines;

/// <summary>
/// A column the schema says is each row's weight: how many birds a row of a flock stands for. It is handed over beside the
/// answers, as declared, to whatever learns and to the report, and it is never a feature; a row it cannot weigh is refused.
/// </summary>
public sealed class WeightColumnTests
{
    // Forty days of a flock: the age, how many birds the row stands for, and the gain, which the age decides.
    private static InMemoryRowSource Flocks(int count = 40, Func<int, string?>? birds = null) => new(
        ["Age", "Birds", "Gain"],
        [.. Enumerable.Range(1, count).Select<int, IReadOnlyList<string?>>(row =>
        [
            row.ToString(CultureInfo.InvariantCulture),
            birds is null ? (1000 * (1 + (row % 4))).ToString(CultureInfo.InvariantCulture) : birds(row),
            ((2 * row) + (row % 3)).ToString(CultureInfo.InvariantCulture),
        ])]);

    private static PipelineBuilder Declared(Func<int, string?>? birds = null) =>
        Pdd.Create().Read(Flocks(birds: birds), "flocks").Declare(schema => schema.Number("Age", "Gain").Weight("Birds"));

    [Fact]
    public void TheWeightPart_IsWrittenOnlyWhereItIsSaid_AndReadBackAsIt()
    {
        var declaration = Declared().Declaration;
        var json = declaration.ToJson();
        var columns = JsonDocument.Parse(json).RootElement.GetProperty("declaration")[1].GetProperty("columns");

        Assert.True(columns[2].GetProperty("weight").GetBoolean());
        Assert.All([0, 1], at => Assert.False(columns[at].TryGetProperty("weight", out _)));
        Assert.Equal(declaration, PipelineDeclaration.FromJson(json, StepCatalog.BuiltIn()));
        Assert.Equal("Birds", PipelineDeclaration.FromJson(json, StepCatalog.BuiltIn()).WeightColumn);
        Assert.DoesNotContain("\"weight\"", Pdd.Create().Read(Flocks(), "flocks").Declare(schema => schema.Number("Age", "Birds", "Gain")).Declaration.ToJson(), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(ColumnKind.Text, false, "number")]
    [InlineData(ColumnKind.Boolean, false, "number")]
    [InlineData(ColumnKind.Integer, true, "id")]
    public void AWeightThatIsNoNumber_OrIsTheIdToo_IsRefused(ColumnKind kind, bool id, string says)
    {
        var refused = Assert.Throws<ArgumentException>(() => new DeclareStep([new ColumnDeclaration("Birds", kind, false) { Weight = true, Id = id }]));

        Assert.Contains("'Birds'", refused.Message, StringComparison.Ordinal);
        Assert.Contains(says, refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TwoWeights_AreRefused_NamingBoth()
    {
        var refused = Assert.Throws<ArgumentException>(() => new DeclareStep(
        [
            new ColumnDeclaration("Birds", ColumnKind.Integer, false) { Weight = true },
            new ColumnDeclaration("Gain", ColumnKind.Number, false) { Weight = true },
        ]));

        Assert.Contains("'Birds'", refused.Message, StringComparison.Ordinal);
        Assert.Contains("'Gain'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheWeightNamedAsTheAnswer_IsRefusedByName()
    {
        var fault = Assert.Single(Assert.Throws<DeclarationException>(() => Declared().SplitAtRandom(0.6, 0.2).Target("Birds")).Faults);

        Assert.Equal("target", fault.Verb);
        Assert.Contains("'Birds'", fault.Message, StringComparison.Ordinal);
        Assert.Contains("weight", fault.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheWeight_IsHandedOverBesideTheAnswersAsDeclared_AndNeverAsAFeature()
    {
        var prepared = Declared().SplitAtRandom(0.6, 0.2).Target("Gain").Build().Run();

        foreach (var part in new[] { Part.Train, Part.Validation, Part.Test })
        {
            var batch = prepared.Batch(part);

            Assert.Equal(["Age"], batch.FeatureNames);
            Assert.Equal(batch.Features.Select(row => 1000.0 * (1 + ((int)row[0] % 4))), batch.Weights!);
        }

        Assert.Null(Pdd.Create().Read(Flocks(), "flocks").Declare(schema => schema.Number("Age", "Birds", "Gain")).Drop("Birds")
            .SplitAtRandom(0.6, 0.2).Target("Gain").Build().Run().Batch(Part.Train).Weights);
    }

    [Theory]
    [InlineData("gap")]
    [InlineData("NaN")]
    [InlineData("-1")]
    public void ARowItCannotWeigh_IsRefusedWhereItIsHandedOver_NamingTheRow(string birds)
    {
        var prepared = Declared(row => row == 7 ? (birds is "gap" ? null : birds) : "1000").SplitAtRandom(0.6, 0.2).Target("Gain").Build().Run();
        var part = new[] { Part.Train, Part.Validation, Part.Test }.Single(each => prepared.ReadAtOf(each).Contains(6));

        var refused = Assert.Throws<InvalidOperationException>(() => prepared.Batch(part));

        Assert.Contains("Row 7", refused.Message, StringComparison.Ordinal);
        Assert.Contains("'Birds'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void APartWhoseRowsAllWeighNought_IsRefused_ForItWouldCountNothing()
    {
        var prepared = Declared(_ => "0").SplitAtRandom(0.6, 0.2).Target("Gain").Build().Run();

        Assert.Contains("nought", Assert.Throws<InvalidOperationException>(() => prepared.Batch(Part.Train)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ARowServed_IsNeverAskedForItsWeight()
    {
        var prepared = Declared().SplitAtRandom(0.6, 0.2).Target("Gain").Build().Run();
        var served = prepared.Served(new InMemoryRowSource(["Age"], [["3"], ["5"]]));

        Assert.Equal([[3.0], [5.0]], served.Features);
    }

    [Fact]
    public void AProfileOfEveryColumn_LeavesTheWeightOut()
    {
        var every = Declared().SplitAtRandom(0.6, 0.2).Profile().Build().Run();

        Assert.DoesNotContain("Birds", ((DataProfile)every.Evidence[3]).Columns.Select(column => column.Name));
    }

    [Fact]
    public void TheReport_WeighsEveryRow_AndItsBaselineIsTheTrainingRowsWeightedAverage()
    {
        var prepared = Declared().SplitAtRandom(0.6, 0.2).Target("Gain")
            .Report(report => report.Measure(Metric.Rmse).On(Part.Validation).As(Shown.Numbers)).Build().Run();
        var train = prepared.Batch(Part.Train);
        var validation = prepared.Batch(Part.Validation);
        var average = train.Labels!.Select((answer, row) => answer * train.Weights![row]).Sum() / train.Weights!.Sum();

        var measured = prepared.Measure([new PartPredictions(validation, [.. validation.Labels!.Select(_ => new[] { 0.0 })])]).Parts.Single().Values.Single();

        Assert.Equal(WeightedRmse(validation, _ => 0), measured.Value, 9);
        Assert.Equal(WeightedRmse(validation, _ => average), measured.Baseline, 9);
        Assert.NotEqual(Math.Sqrt(validation.Labels!.Average(answer => answer * answer)), measured.Value, 3);
    }

    [Theory]
    [InlineData(Metric.Rmse)]
    [InlineData(Metric.Mae)]
    [InlineData(Metric.R2)]
    [InlineData(Metric.Mape)]
    [InlineData(Metric.Coverage)]
    [InlineData(Metric.Width)]
    [InlineData(Metric.Accuracy)]
    [InlineData(Metric.Precision)]
    [InlineData(Metric.Recall)]
    [InlineData(Metric.F1)]
    [InlineData(Metric.Auc)]
    [InlineData(Metric.Brier)]
    [InlineData(Metric.Emd)]
    [InlineData(Metric.Kl)]
    [InlineData(Metric.Rps)]
    public void EveryMeasure_CountsARowOfWholeWeightK_AsKCopiesOfIt(Metric metric)
    {
        var rows = RowsFor(metric);
        int[] copies = [.. Enumerable.Range(0, rows.Actual.Length).Select(row => 1 + (row * 2 % 3))];

        var weighted = new Answered(rows.Actual, rows.Predicted) { Margins = [0.6], Weights = [.. copies.Select(copy => (double)copy)] }.Of(metric, 0);
        var repeated = new Answered(Repeated(rows.Actual, copies), Repeated(rows.Predicted, copies)) { Margins = [0.6] }.Of(metric, 0);
        var half = rows.Actual.Length / 2;

        // Rows joined from several sets, as an ensemble across folds joins its folds, keep every row's weight.
        Answered Rows(Range range) => new(rows.Actual[range], rows.Predicted[range]) { Margins = [0.6], Weights = [.. copies[range].Select(copy => (double)copy)] };

        Assert.Equal(repeated, weighted, 12);
        Assert.Equal(weighted, Answered.Joined([Rows(..half), Rows(half..)]).Of(metric, 0), 12);
    }

    // Amounts, classes or shares, as the measure reads them: answers and what was said of them, a row each.
    private static SaidRows RowsFor(Metric metric) => metric switch
    {
        Metric.Accuracy or Metric.Precision or Metric.Recall or Metric.F1 or Metric.Auc or Metric.Brier =>
            new([[1], [0], [1], [0], [1], [0]], [[0.8], [0.3], [0.4], [0.6], [0.7], [0.4]]),
        Metric.Emd or Metric.Kl or Metric.Rps =>
            new([[0.2, 0.5, 0.3], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8], [0.3, 0.3, 0.4]], [[0.3, 0.4, 0.3], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.3, 0.4, 0.3]]),
        _ => new([[1.0], [2.5], [4.0], [3.0], [0.5]], [[1.5], [2.0], [4.5], [2.0], [1.5]]),
    };

    private static double[][] Repeated(double[][] rows, int[] copies) => [.. copies.SelectMany((count, row) => Enumerable.Repeat(rows[row], count))];

    private readonly record struct SaidRows(double[][] Actual, double[][] Predicted);

    private static double WeightedRmse(Batch batch, Func<int, double> predicted) =>
        Math.Sqrt(batch.Labels!.Select((answer, row) => batch.Weights![row] * Math.Pow(answer - predicted(row), 2)).Sum() / batch.Weights!.Sum());
}
