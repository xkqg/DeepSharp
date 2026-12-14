// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>Each answer of a part's rows as a class, nought or one: the class held, and the class predicted.</summary>
/// <param name="held">Each row's answers as held.</param>
/// <param name="predicted">Each row's answers as predicted.</param>
/// <param name="rows">The rows, each counting as one or by its weight in a measure; a confusion matrix counts rows.</param>
internal sealed class Classed(bool[][] held, bool[][] predicted, RowReduction rows)
{
    // An answer within a millionth of nought or one is that class: a way back is held to leading back within as much.
    private const double Tolerance = 1e-6;

    private bool[][] Held { get; } = held;

    private bool[][] Predicted { get; } = predicted;

    private int Width => Held[0].Length;

    /// <summary>Finds the first answer of a row that is no class, neither nought nor one.</summary>
    /// <param name="answers">A row's answers.</param>
    /// <param name="column">The first answer that is no class, when there is one.</param>
    /// <returns>Whether the row holds an answer that is no class.</returns>
    internal static bool TryFindNoClass(double[] answers, out int column)
    {
        column = Array.FindIndex(answers, value => Math.Abs(value) > Tolerance && Math.Abs(value - 1) > Tolerance);

        return column >= 0;
    }

    /// <summary>Whether an answer as held is a class held.</summary>
    /// <param name="answer">The answer.</param>
    /// <returns><see langword="true"/> above a half.</returns>
    internal static bool IsHeld(double answer) => answer > 0.5;

    /// <summary>Whether a chance predicted names its class.</summary>
    /// <param name="chance">The chance.</param>
    /// <returns><see langword="true"/> at a half or more.</returns>
    internal static bool IsNamed(double chance) => chance >= 0.5;

    /// <summary>The classes a row of predictions names: each answer at a half or more when a row holds any number of them; the ones likeliest when it holds so many, an earlier answer first among equals.</summary>
    /// <param name="predicted">A row's predictions.</param>
    /// <param name="ones">How many answers a row holds as one; nought for any number.</param>
    /// <returns>For each answer, whether the row's predictions name it.</returns>
    internal static bool[] Named(double[] predicted, int ones)
    {
        if (ones == 0)
        {
            return [.. predicted.Select(IsNamed)];
        }

        var named = new bool[predicted.Length];

        foreach (var column in Enumerable.Range(0, predicted.Length).OrderByDescending(column => predicted[column]).Take(ones))
        {
            named[column] = true;
        }

        return named;
    }

    /// <summary>A measure that counts classes.</summary>
    /// <param name="metric">Accuracy, precision or recall.</param>
    /// <returns>Its value.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The measure is none of the three.</exception>
    /// <remarks>
    /// Accuracy asks every answer of a row to be right, scikit-learn's accuracy of labels; precision and recall are taken
    /// for each answer and averaged over the answers, each counting alike — for one answer, its own.
    /// </remarks>
    public double Of(Metric metric) => metric switch
    {
        Metric.Accuracy => rows.Count(row => Held[row].AsSpan().SequenceEqual(Predicted[row])) / rows.Count(_ => true),
        Metric.Precision => Averaged(column => Share(Both(column), rows.Count(row => Predicted[row][column]))),
        Metric.Recall => Averaged(column => Share(Both(column), rows.Count(row => Held[row][column]))),
        Metric.F1 => Averaged(column => Share(2 * Both(column), rows.Count(row => Held[row][column]) + rows.Count(row => Predicted[row][column]))),
        _ => throw new ArgumentOutOfRangeException(nameof(metric), metric, "A measure that counts classes is accuracy, precision, recall or f1."),
    };

    /// <summary>The confusion matrices of these classes, beside those of another prediction of the same rows.</summary>
    /// <param name="baseline">The classes predicting the training rows' average names.</param>
    /// <param name="answers">The answers' names.</param>
    /// <param name="ones">How many answers a row holds as one; nought for any number.</param>
    /// <returns>One matrix across the answers when a row holds exactly one; one for each answer otherwise.</returns>
    public IReadOnlyList<Confusion> Confusions(Classed baseline, IReadOnlyList<string> answers, int ones) =>
        ones == 1
            ? [new Confusion(null, answers, Across(), baseline.Across())]
            : [.. Enumerable.Range(0, answers.Count).Select(column => new Confusion(answers[column], ["0", "1"], Within(column), baseline.Within(column)))];

    // One matrix across the answers: the answer a row holds against the answer predicted for it.
    private int[][] Across()
    {
        var counts = Enumerable.Range(0, Width).Select(_ => new int[Width]).ToArray();

        foreach (var row in rows.Rows())
        {
            counts[Array.IndexOf(Held[row], true)][Array.IndexOf(Predicted[row], true)]++;
        }

        return counts;
    }

    // One matrix for one answer: nought or one held against nought or one predicted.
    private int[][] Within(int column)
    {
        int[][] counts = [new int[2], new int[2]];

        foreach (var row in rows.Rows())
        {
            counts[Held[row][column] ? 1 : 0][Predicted[row][column] ? 1 : 0]++;
        }

        return counts;
    }

    private double Both(int column) => rows.Count(row => Held[row][column] && Predicted[row][column]);

    // A share of none is nought, as scikit-learn counts a precision or a recall with nothing to count.
    private static double Share(double part, double whole) => whole == 0 ? 0 : part / whole;

    private double Averaged(Func<int, double> column) => Enumerable.Range(0, Width).Average(column);
}
