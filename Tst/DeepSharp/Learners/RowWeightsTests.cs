// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Learners.Networks;
using DeepSharp.Networks;
using DeepSharp.Pipelines;
using DeepSharp.Tensors;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// Rows that stand for different numbers of birds: a row's weight counts in what a network is trained by, in the validation
/// loss that chooses between epochs and trials, and in the report's measures — one rule, the same number on every side.
/// </summary>
public sealed class RowWeightsTests
{
    private static Tensor Column(params float[] values) => Tensor.From(new Shape(values.Length, 1), values);

    [Fact]
    public void ARowsWeights_AreScaledSoTheirMeanIsOne()
    {
        var rows = new TrainingData(Column(1, 2, 3, 4), Column(0, 0, 0, 0)) { Weights = [1, 3, 2, 2] };

        Assert.Equal([0.5, 1.5, 1.0, 1.0], rows.Weights!);
        Assert.Null(new TrainingData(Column(1), Column(0)).Weights);
    }

    [Theory]
    [InlineData(new[] { double.NaN, 1, 1 })]
    [InlineData(new[] { double.PositiveInfinity, 1, 1 })]
    [InlineData(new[] { -1.0, 1, 1 })]
    [InlineData(new[] { 0.0, 0, 0 })]
    [InlineData(new[] { 1.0, 1 })]
    public void AWeightThatIsNoFiniteNumber_BelowNought_EveryOneNought_OrOneForEachRowMissing_IsRefused(double[] weights)
    {
        Assert.Throws<ArgumentException>(() => new TrainingData(Column(1, 2, 3), Column(0, 0, 0)) { Weights = weights });
    }

    [Fact]
    public void ALossThatTakesItsMeansItself_RefusesRowsOfWeight_AndOneThatComputesNothing_EveryBatch()
    {
        var rows = new TrainingData(Column(1, 2), Column(0, 0));
        var weighed = new TrainingData(Column(1, 2), Column(0, 0)) { Weights = [1, 2] };

        Assert.Equal(1.5f, new OwnMean().Of(rows.Features, rows, new CpuBackend()).Values[0]);
        Assert.Throws<NotSupportedException>(() => new OwnMean().Of(rows.Features, weighed, new CpuBackend()));
        Assert.Throws<NotSupportedException>(() => new NoLoss().Of(rows.Features, rows.Answers, new CpuBackend()));
        Assert.Throws<ArgumentException>(() => new AcrossTheRows().Of(rows.Features, weighed, new CpuBackend()));
    }

    [Fact]
    public void AWeightedRow_KeepsItsWeightInEveryBatch()
    {
        // Batches of two hold rows whose weights average two and a half, one and a half and three and a half: the validation
        // loss is still the part's weighted mean, every row counted by its weight against the whole part's.
        var compiled = new LayerStack(new Dense(1, 1, new RandomStream(5).Draw("initialise:0", 0, 0))).Compile(new Sgd(0.01), new MeanSquaredError());
        var train = new TrainingData(Column(1, 2, 3, 4, 5, 6), Column(2, 4, 6, 8, 10, 12)) { Weights = [1, 5, 1, 2, 1, 3] };
        var validation = new TrainingData(Column(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f), Column(1, 3, 5, 7, 9, 11)) { Weights = [1, 4, 1, 2, 6, 1] };

        var history = compiled.Fit(train, validation, new FitOptions(seed: 3) { Epochs = 1, BatchSize = 2 });
        var predicted = compiled.Network.Predict(validation.Features, compiled.Loss, new CpuBackend()).Values.ToArray();
        double[] weights = [1, 4, 1, 2, 6, 1];
        var expected = weights.Select((weight, row) => weight * Math.Pow(predicted[row] - validation.Answers.Values[row], 2)).Sum() / weights.Sum();

        Assert.Equal(expected, history.Epochs[0].ValidationLoss!.Value, expected * 1e-6);
    }

    [Fact]
    public void TheValidationLossOfAWeightedPart_IsTheSquareOfTheRmseTheReportMeasuresOnIt()
    {
        var trained = Flocks().Train();
        var validation = trained.Measures!.Parts.Single(part => part.Part == Part.Validation);
        var rmse = validation.Values.Single(measured => measured.Metric == Metric.Rmse).Value;
        var unweighted = validation.Actual.Select((row, at) => Math.Pow(row[0] - validation.Predicted[at][0], 2)).Average();

        Assert.Equal(rmse * rmse, trained.History!.Epochs[^1].ValidationLoss!.Value, rmse * rmse * 1e-5);
        Assert.NotEqual(unweighted, rmse * rmse, unweighted * 1e-2);
        Assert.Equal(["Age"], trained.TrainedOn.Features);
    }

    // Eighty days of flocks, each row a number of birds, trained in batches of four so a part's rows are judged a few at a time.
    private static Pipeline Flocks()
    {
        var source = new InMemoryRowSource(
            ["Age", "Birds", "Gain"],
            [.. Enumerable.Range(1, 80).Select<int, IReadOnlyList<string?>>(row =>
            [
                (row / 8.0).ToString(CultureInfo.InvariantCulture),
                (1000 * (1 + (row * 7 % 5))).ToString(CultureInfo.InvariantCulture),
                ((row / 4.0) + (row % 3)).ToString(CultureInfo.InvariantCulture),
            ])]);

        return Pdd.Create().Read(source, "flocks")
            .Declare(schema => schema.Number("Age", "Gain").Weight("Birds"))
            .SplitAtRandom(0.6, 0.2)
            .Target("Gain")
            .Normalise("Age", Scale.MidRange)
            .Report(report => report.Measure(Metric.Rmse).On(Part.Validation).As(Shown.Numbers))
            .WithTorch(network => network.Dense(1).Adam(0.01).MeanSquaredError().Run(seed: 1, epochs: 3, batch: 4))
            .Build();
    }

    private sealed class OwnMean : Loss
    {
        public override OutputActivation Activation => OutputActivation.Identity;

        protected override Tensor Computed(Tensor outputs, Tensor answers, ITensorBackend backend) => backend.Mean(outputs);
    }

    private sealed class NoLoss : Loss
    {
        public override OutputActivation Activation => OutputActivation.Identity;
    }

    private sealed class AcrossTheRows : Loss
    {
        public override OutputActivation Activation => OutputActivation.Identity;

        protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction) => reduction.Mean(reduction.Backend.Transpose(outputs));
    }
}
