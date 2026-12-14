// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Pipelines;

/// <summary>
/// A correction after the model fits nothing: each answer is moved by the errors the model made on the earlier rows of its key
/// that it did not learn from, among the rows answered beside it. A key whose earlier rows are training rows alone keeps the
/// model's answer, and a row served alone with its key's earlier answered rows is moved as it is in the set.
/// </summary>
/// <remarks>
/// Twenty rows in the order of t: 1 to 10 train, every one of them an error of a hundred, 11 to 15 validation, 16 to 20 test. A
/// model that says x makes, on the test rows, an error of 5 on 16 (B), 2 on 17 (A), 4 on 18 (A), 7 on 19 (B) and 0 on 20 (A).
/// </remarks>
public class CorrectionTests
{
    private const string Rows =
        "t,key,x,y\n"
        + "1,A,0,100\n2,B,0,100\n3,A,0,100\n4,B,0,100\n5,A,0,100\n6,B,0,100\n7,A,0,100\n8,B,0,100\n9,A,0,100\n10,B,0,100\n"
        + "11,A,0,1\n12,B,0,1\n13,A,0,1\n14,B,0,1\n15,A,0,1\n"
        + "16,B,0,5\n17,A,0,2\n18,A,0,4\n19,B,0,7\n20,A,0,0\n";

    private static PreparedData Prepared(CorrectStep correction) =>
        Pdd.Create()
            .Read(CsvRowSource.FromText(Rows), "rows")
            .Declare(schema => schema.Integer("t").Category("key").Number("x", "y"))
            .SplitByTime("t", train: 0.5, validation: 0.25)
            .Target("y")
            .Add(correction)
            .Drop("key")
            .Report(report => report.Measure(Metric.Mae).On(Part.Train, Part.Test).As(Shown.Numbers))
            .Build()
            .Run();

    /// <summary>A model that says x, for the rows a part hands over.</summary>
    /// <param name="prepared">The run.</param>
    /// <param name="part">The part.</param>
    /// <returns>One answer a row: its x.</returns>
    internal static PartPredictions SaysX(PreparedData prepared, Part part)
    {
        var batch = prepared.Batch(part);
        var x = batch.FeatureNames.ToList().IndexOf("x");

        return new PartPredictions(batch, [.. batch.Features.Select(row => new[] { row[x] })]);
    }

    // What the measures hold as the model's answer for each row of a part, by its t.
    private static Dictionary<int, double> Measured(PreparedData prepared, Part part)
    {
        var measured = prepared.Measure([SaysX(prepared, Part.Train), SaysX(prepared, Part.Test)]).Parts.Single(each => each.Part == part);
        var batch = prepared.Batch(part);
        var t = batch.FeatureNames.ToList().IndexOf("t");

        return Enumerable.Range(0, batch.RowCount).ToDictionary(row => (int)batch.Features[row][t], row => measured.Predicted[row][0]);
    }

    [Fact]
    public void ARowReadsTheErrorsOfTheEarlierRowsOfItsKeyTheModelDidNotLearnFrom_AndAKeyWithTrainingRowsAloneBeforeItReadsNothing()
    {
        var test = Measured(Prepared(new CorrectStep("key", ["t"], 0)), Part.Test);

        // 16 and 17: their keys' earlier rows are training rows alone, so they keep what the model said.
        Assert.Equal(new Dictionary<int, double> { [16] = 0, [17] = 0, [18] = 2, [19] = 5, [20] = 3 }, test);

        // A training row reads nothing: the model learned from the rows its errors would come from.
        Assert.All(Measured(Prepared(new CorrectStep("key", ["t"], 0)), Part.Train).Values, answer => Assert.Equal(0, answer));
    }

    [Fact]
    public void AWeight_PullsAKeyWithFewEarlierErrorsTowardsNone_AndADistance_LeavesOutTheRowsNotYetKnown()
    {
        // A weight of two rows beside 18's one earlier error of 2: 2 / 3. Beside 20's two, 2 and 4: 6 / 4.
        var shrunk = Measured(Prepared(new CorrectStep("key", ["t"], 2)), Part.Test);

        Assert.Equal(2 / 3.0, shrunk[18], 12);
        Assert.Equal(6 / 4.0, shrunk[20], 12);

        // Two before at least: 18 reads no row of A, 20 reads 17 and 18 still; 19 reads nothing of B, whose 16 is three before.
        var later = Measured(Prepared(new CorrectStep("key", ["t"], 0) { Distance = 2 }), Part.Test);

        Assert.Equal(new Dictionary<int, double> { [16] = 0, [17] = 0, [18] = 0, [19] = 5, [20] = 3 }, later);

        // The median reads the middle error and takes no weight.
        Assert.Equal(3, Measured(Prepared(new CorrectStep("key", ["t"], 0) { Summary = CorrectionSummary.Median }), Part.Test)[20], 12);
        Assert.Throws<ArgumentOutOfRangeException>(() => new CorrectStep("key", ["t"], 2) { Summary = CorrectionSummary.Median });
        Assert.Throws<ArgumentOutOfRangeException>(() => new CorrectStep("key", ["t"], 0) { Summary = (CorrectionSummary)2 });
    }

    [Fact]
    public void ARowServedAlone_WithTheEarlierAnsweredRowsOfItsKey_IsMovedAsItIsInTheSet()
    {
        var prepared = Prepared(new CorrectStep("key", ["t"], 0));
        var features = prepared.Batch(Part.Test).FeatureNames;
        var model = new ServedAnswer(prepared, Needs.Numbers, new LearnedFrom("model", features));

        // 17 and 18 handed in with their answers, 20 asked for: it reads their errors, 2 and 4, as it does in the set.
        var answered = model.Answered(
            CsvRowSource.FromText("t,key,x,y\n17,A,0,2\n18,A,0,4\n20,A,0,\n"),
            served => [.. served.Features.Select(row => new[] { row[features.ToList().IndexOf("x")] })],
            interval: null);

        Assert.Equal(3, answered.Answers[2][0]);
        Assert.Equal(Measured(prepared, Part.Test)[20], answered.Answers[2][0]);

        // Alone, beside nothing but a row of no key, it keeps what the model said, and so does that row.
        var alone = model.Answered(CsvRowSource.FromText("t,key,x,y\n19,,0,7\n20,A,0,\n"), served => [[0.0], [0.0]], interval: null);

        Assert.Equal([0.0, 0.0], alone.Answers.Select(answer => answer[0]));
    }
}
