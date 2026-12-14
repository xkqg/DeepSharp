// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>The answers of a part's rows in their own units, and what was predicted for each, in the same units.</summary>
/// <param name="actual">Each row's answers.</param>
/// <param name="predicted">What was predicted for each row, as many numbers as it has answers.</param>
/// <remarks>
/// The measures of amounts and of classes are scikit-learn's, an amount of several columns measured column by column and
/// averaged, each column counting alike. The measures of shares follow scipy's definitions and Weigel's: each row divided by its
/// own total, compared row by row, and the rows averaged. A row counts by its weight, when the rows have one, as
/// scikit-learn's <c>sample_weight</c> counts it: a row of weight two as two rows of one.
/// </remarks>
internal sealed class Answered(IReadOnlyList<double[]> actual, IReadOnlyList<double[]> predicted)
{
    /// <summary>Each row's answers.</summary>
    public IReadOnlyList<double[]> Actual { get; } = actual;

    /// <summary>What was predicted for each row.</summary>
    public IReadOnlyList<double[]> Predicted { get; } = predicted;

    /// <summary>How many of the answers, from the first, stand in the output's order; every one, unless said.</summary>
    public int? InTheOrder { get; init; }

    /// <summary>The margin each answer's prediction is given on either side, when there is an interval.</summary>
    public IReadOnlyList<double>? Margins { get; init; }

    /// <summary>How much each row counts; each alike, unless said.</summary>
    public IReadOnlyList<double>? Weights { get; init; }

    private int Width => Actual[0].Length;

    /// <summary>Several sets of rows answered alike, as one, one after another.</summary>
    /// <param name="parts">The rows, each set with its answers, predictions and weights; the first's order and margins stand for all.</param>
    /// <returns>Every row of every set, in order, each with its weight where the first set's rows are weighed.</returns>
    public static Answered Joined(IReadOnlyList<Answered> parts) =>
        new([.. parts.SelectMany(part => part.Actual)], [.. parts.SelectMany(part => part.Predicted)])
        {
            InTheOrder = parts[0].InTheOrder,
            Margins = parts[0].Margins,
            Weights = parts[0].Weights is null ? null : [.. parts.SelectMany(part => part.Weights!)],
        };

    private RowReduction Rows => new(Actual.Count, Weights);

    /// <summary>A measure that is a number.</summary>
    /// <param name="metric">The measure: any but the confusion matrix.</param>
    /// <param name="ones">How many answers a row holds as one, when they are classes; nought for any number.</param>
    /// <returns>Its value.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The measure is the confusion matrix, or none of the measures.</exception>
    public double Of(Metric metric, int ones) => metric switch
    {
        Metric.Rmse => Averaged(RootMeanSquared),
        Metric.Mae => Averaged(MeanAbsolute),
        Metric.R2 => Averaged(Explained),
        Metric.Accuracy or Metric.Precision or Metric.Recall or Metric.F1 => Classes(ones).Of(metric),
        Metric.Emd => RowByRow(InTheOrder ?? Width, Moved),
        Metric.Kl => RowByRow(Width, Divergence),
        Metric.Rps => RowByRow(InTheOrder ?? Width, Ranked),
        Metric.Mape => Averaged(AbsolutePercentage),
        Metric.Auc => Averaged(AreaUnderTheCurve),
        Metric.Coverage => Averaged(column => Rows.Mean(row => Math.Abs(Actual[row][column] - Predicted[row][column]) <= Margin(column) ? 1.0 : 0.0)),
        Metric.Width => Averaged(column => 2 * Margin(column)),
        Metric.Brier => ones == 1 && Width > 1
            ? Rows.Mean(row => Enumerable.Range(0, Width).Sum(column => Squared(Predicted[row][column] - Actual[row][column])))
            : Averaged(column => Rows.Mean(row => Squared(Predicted[row][column] - Actual[row][column]))),
        _ => throw new ArgumentOutOfRangeException(nameof(metric), metric, "A measure that is a number is one of the measures, and the confusion matrix is none."),
    };

    // The margin of an answer; an interval's measure is taken of predictions that have one.
    private double Margin(int column) =>
        (Margins ?? throw new InvalidOperationException("Coverage and width are measured of an interval, and these predictions have no margins.")).ElementAt(column);

    /// <summary>Whether every answer of a column is the same class in these rows, which leaves no area under a curve.</summary>
    /// <param name="column">The answer.</param>
    /// <returns><see langword="true"/> when no row holds it, or every row does.</returns>
    public bool OneClassIn(int column) => Actual.All(row => row[column] > 0.5) || Actual.All(row => row[column] <= 0.5);

    // The size of each error over the size of its answer, averaged: scikit-learn's mean absolute percentage error, of answers
    // none of which is nought.
    private double AbsolutePercentage(int column) => Rows.Mean(row => Math.Abs(Actual[row][column] - Predicted[row][column]) / Math.Abs(Actual[row][column]));

    // The chance a row that holds the class is given a higher chance than one that does not, ties counting half: the sum of the
    // ranks of the rows that hold it, less what they would sum to below every other, over the pairs — Mann and Whitney's count,
    // which is the area scikit-learn's curve encloses, ties given the average of their ranks; a row of weight two ranked as
    // two rows of one.
    private double AreaUnderTheCurve(int column)
    {
        var rows = Rows;
        var order = rows.Rows().OrderBy(row => Predicted[row][column]).ToArray();
        var ranks = new double[order.Length];
        var below = 0.0;

        for (var start = 0; start < order.Length;)
        {
            var end = start;

            while (end + 1 < order.Length && Predicted[order[end + 1]][column].Equals(Predicted[order[start]][column]))
            {
                end++;
            }

            var tied = order[start..(end + 1)];
            var weight = tied.Sum(rows.WeightOf);

            foreach (var row in tied)
            {
                ranks[row] = below + ((weight + 1) / 2);
            }

            below += weight;
            start = end + 1;
        }

        var ones = rows.Count(row => Actual[row][column] > 0.5);
        var noughts = rows.Count(row => Actual[row][column] <= 0.5);

        return (rows.Sum(row => Actual[row][column] > 0.5 ? ranks[row] : 0) - (ones * (ones + 1) / 2)) / (ones * noughts);
    }

    /// <summary>The classes the rows hold and the classes the predictions name.</summary>
    /// <param name="ones">How many answers a row holds as one; nought for any number.</param>
    /// <returns>Each answer of each row, nought or one, held and predicted.</returns>
    public Classed Classes(int ones) =>
        new([.. Actual.Select(row => row.Select(value => value > 0.5).ToArray())], [.. Predicted.Select(row => Named(row, ones))], Rows);

    // The classes a row of predictions names: each answer at a half or more when a row holds any number of them; the ones
    // likeliest when it holds so many, an earlier answer first among equals.
    private static bool[] Named(double[] predicted, int ones)
    {
        if (ones == 0)
        {
            return [.. predicted.Select(value => value >= 0.5)];
        }

        var named = new bool[predicted.Length];

        foreach (var column in Enumerable.Range(0, predicted.Length).OrderByDescending(column => predicted[column]).Take(ones))
        {
            named[column] = true;
        }

        return named;
    }

    // Column by column, averaged over the columns, each counting alike: scikit-learn's multioutput='uniform_average'.
    private double Averaged(Func<int, double> column) => Enumerable.Range(0, Width).Average(column);

    private double RootMeanSquared(int column) => Math.Sqrt(Rows.Mean(row => Squared(Actual[row][column] - Predicted[row][column])));

    private double MeanAbsolute(int column) => Rows.Mean(row => Math.Abs(Actual[row][column] - Predicted[row][column]));

    // One less the squared errors over the squared distances from the part's own mean; one where nothing is left over, and
    // nought where the answers never vary and something is, as scikit-learn keeps it finite.
    private double Explained(int column)
    {
        var mean = Rows.Mean(row => Actual[row][column]);
        var left = Rows.Sum(row => Squared(Actual[row][column] - Predicted[row][column]));
        var spread = Rows.Sum(row => Squared(Actual[row][column] - mean));

        return left == 0 ? 1 : spread == 0 ? 0 : 1 - (left / spread);
    }

    private static double Squared(double value) => value * value;

    // Row by row, the first answers of each row and of its prediction each divided by their own total, compared as shares,
    // and the rows averaged.
    private double RowByRow(int answers, Func<double[], double[], double> compared) =>
        Rows.Mean(row => compared(Shares(Actual[row], answers), Shares(Predicted[row], answers)));

    private static double[] Shares(double[] row, int answers)
    {
        var total = row.Take(answers).Sum();

        return [.. row.Take(answers).Select(value => value / total)];
    }

    // How far the predicted shares have to move to be the answer's: the distance between the two, added up band by band, at
    // every threshold but the last, where both are one.
    private static double Moved(double[] held, double[] said) => Below(held, said).Sum(Math.Abs);

    // The squared distance between the two added up band by band, at every threshold but the last.
    private static double Ranked(double[] held, double[] said) => Below(held, said).Sum(Squared);

    private static IEnumerable<double> Below(double[] held, double[] said)
    {
        var apart = 0.0;

        for (var band = 0; band < held.Length - 1; band++)
        {
            apart += held[band] - said[band];

            yield return apart;
        }
    }

    // The answer's shares times the logarithm of each over the prediction's: nought where the answer holds nothing, and
    // without end where it holds something the prediction gives nothing.
    private static double Divergence(double[] held, double[] said) =>
        Enumerable.Range(0, held.Length).Sum(at => held[at] is 0 ? 0 : said[at] is 0 ? double.PositiveInfinity : held[at] * Math.Log(held[at] / said[at]));
}

/// <summary>A part's rows as a measure takes them: each counting as one, or by its weight.</summary>
/// <param name="count">How many rows there are.</param>
/// <param name="weights">How much each row counts; each alike, when nothing.</param>
internal sealed class RowReduction(int count, IReadOnlyList<double>? weights)
{
    /// <summary>The rows, by their places.</summary>
    /// <returns>Every place, from nought.</returns>
    public IEnumerable<int> Rows() => Enumerable.Range(0, count);

    /// <summary>How much one row counts.</summary>
    /// <param name="row">The row's place.</param>
    /// <returns>Its weight; one, when the rows have none.</returns>
    public double WeightOf(int row) => weights?[row] ?? 1;

    /// <summary>The mean of a value of each row, each row counting by its weight.</summary>
    /// <param name="ofRow">The value of a row.</param>
    /// <returns>The mean.</returns>
    public double Mean(Func<int, double> ofRow) => weights is null ? Rows().Average(ofRow) : Sum(ofRow) / weights.Sum();

    /// <summary>The sum of a value of each row, each row counting by its weight.</summary>
    /// <param name="ofRow">The value of a row.</param>
    /// <returns>The sum.</returns>
    public double Sum(Func<int, double> ofRow) => weights is null ? Rows().Sum(ofRow) : Rows().Sum(row => weights[row] * ofRow(row));

    /// <summary>How many rows hold, each row counting by its weight.</summary>
    /// <param name="holds">Whether a row holds.</param>
    /// <returns>The count.</returns>
    public double Count(Func<int, bool> holds) => Sum(row => holds(row) ? 1 : 0);
}
