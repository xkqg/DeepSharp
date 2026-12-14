// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>
/// A stage after the model: each answer moved by the errors the model made on the earlier rows of the same key, read from rows it
/// did not learn from.
/// </summary>
/// <remarks>
/// <para>
/// It fits nothing. A row's correction is what the earlier errors of its key say — their mean, pulled towards no correction by a
/// weight of <see cref="Shrink"/> rows, or their median — and those errors are the answers less what the model said for them,
/// in the answer's own units. Only rows answered beside it are read, never a row the model learned from: on a part of the run,
/// the rows of that part, which is validation, calibration or test; for an ensemble across folds measured out of fold, each row
/// answered by the member that held it out; for rows served, the earlier rows handed in with their answers. A row whose key has
/// no such earlier row keeps the model's answer.
/// </para>
/// <para>
/// The key and the order are read as the rows were read, before any step changed them, so dropping them as features later
/// changes nothing here. An earlier row is read when it lies strictly before the row, and at least <see cref="Distance"/> before
/// it in the first order column — in days where it holds moments — since the newest rows' answers are not known yet.
/// </para>
/// <para>
/// The chain after a model is the model, then this, then the interval: an interval is worked out from the corrected answers on
/// the rows set aside to calibrate on, and stays the only thing learned there. The weight is declared, or chosen as any
/// declared value is, by the validation measure of a study's candidate pipelines.
/// </para>
/// </remarks>
public sealed record CorrectStep : IPipelineStep<CorrectStep>, IDescribesColumns
{
    private static readonly ColumnParameter KeyKey = new(
        "key", "The column whose value says which rows' errors are read together: a farm, a flock.", "key", ColumnKinds.Any);

    private static readonly ColumnsParameter OrderByKey = new(
        "orderBy", "The columns that say which rows came before a row: the first decides, each next one decides between rows the ones before call equal.",
        ["when"], ColumnKinds.Ordered);

    private static readonly NumberParameter ShrinkKey = new(
        "shrink", "How many rows' worth of weight no correction has beside a key's own earlier errors: the larger, the less a key with few of them is moved. Left out, nothing.", 0)
    {
        AtLeast = 0,
        LeftOut = 0,
    };

    private static readonly NumberParameter DistanceKey = new(
        "distance", "How far before a row, in the first order column, an earlier row has to lie to be read, in days where it holds moments: its answer is known only then. Left out, nothing: every earlier row.", 7)
    {
        AtLeast = 0,
        LeftOut = 0,
    };

    private static readonly OneOfParameter<CorrectionSummary> SummaryKey = new(
        "summary", "What is read of the earlier errors: their mean, pulled towards no correction by the weight, or their median. Left out, the mean.", CorrectionSummary.Mean)
    {
        LeftOut = CorrectionSummary.Mean,
    };

    /// <summary>Declares that each answer is moved by the earlier errors of its key.</summary>
    /// <param name="key">The column whose value says which rows' errors are read together.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <param name="shrink">How many rows' worth of weight no correction has beside a key's earlier errors, nought or more.</param>
    /// <exception cref="ArgumentException">A column has no name, the order names none, or names one twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The weight is below nothing or not a number.</exception>
    public CorrectStep(string key, IEnumerable<string> orderBy, double shrink)
    {
        ArgumentNullException.ThrowIfNull(orderBy);

        Key = KeyKey.Require(key);
        OrderBy = OrderByKey.Require([.. orderBy]);
        Shrink = ShrinkKey.Require(shrink);
    }

    /// <summary>The column whose value says which rows' errors are read together.</summary>
    public string Key { get; }

    /// <summary>The columns that say which rows came before a row, the one that decides first first.</summary>
    public IReadOnlyList<string> OrderBy { get; }

    /// <summary>How many rows' worth of weight no correction has beside a key's earlier errors.</summary>
    public double Shrink { get; }

    /// <summary>How far before a row, in the first order column, an earlier row has to lie to be read; nought for every earlier row.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The distance is below nothing or not a number.</exception>
    public double Distance
    {
        get;
        init => field = DistanceKey.Require(value);
    }

    /// <summary>What is read of the earlier errors: their mean, unless said, or their median.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The summary is none of the words, or the median beside a weight.</exception>
    public CorrectionSummary Summary
    {
        get;
        init => field = value == CorrectionSummary.Mean || (value == CorrectionSummary.Median && Shrink is 0d)
            ? value
            : throw new ArgumentOutOfRangeException(
                nameof(value),
                value,
                "A correction reads the mean of the earlier errors, pulled towards none by the weight, or their median, with no weight: one number to move an answer by.");
    }

    /// <inheritdoc />
    public static string Name => "correct";

    /// <inheritdoc />
    public static string Purpose =>
        "Moves each answer a model gives by the errors it made on the earlier rows of the same key that it did not learn from, fitting nothing.";

    /// <inheritdoc />
    /// <remarks>New in the eighteenth version of the file.</remarks>
    public static int Since => 18;

    /// <inheritdoc />
    public static StepParameters<CorrectStep> Parameters { get; } = new StepParameters<CorrectStep>()
        .With(KeyKey, step => step.Key)
        .With(OrderByKey, step => step.OrderBy)
        .With(ShrinkKey, step => step.Shrink)
        .With(DistanceKey, step => step.Distance)
        .With(SummaryKey, step => step.Summary);

    /// <inheritdoc />
    public string Verb => Name;

    /// <inheritdoc />
    public ColumnState After(ColumnState before) => before;

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    public static CorrectStep ReadFrom(JsonElement element) =>
        new(KeyKey.Read(element), OrderByKey.Read(element), ShrinkKey.Read(element)) { Distance = DistanceKey.Read(element), Summary = SummaryKey.Read(element) };

    /// <summary>What a model said for rows answered together, each moved by the earlier errors of its key among them.</summary>
    /// <param name="rows">The rows: their answers, a gap where a row holds none, what was said for them, and each as it was read.</param>
    /// <returns>What was said, moved; a new list, the one handed in untouched.</returns>
    internal IReadOnlyList<double[]> Corrected(AnsweredTogether rows)
    {
        var count = rows.Predicted.Count;
        var keys = rows.Rows.Select(row => row.Key).ToArray();
        double[][] places = [.. rows.Rows.Select(row => Before(row.Place))];
        double[][] corrected = [.. rows.Predicted.Select(row => (double[])row.Clone())];
        var reading = new EarlierReading(new HowRead(Shrink, 0, [Summary == CorrectionSummary.Median ? HistorySummary.Median : HistorySummary.Mean], []));

        for (var column = 0; column < rows.Predicted.Select(row => row.Length).FirstOrDefault(); column++)
        {
            double Error(int row) => rows.Actual[row][column] - rows.Predicted[row][column];

            var earlier = Enumerable.Range(0, count)
                .Where(row => keys[row] is not null && double.IsFinite(Error(row)))
                .GroupBy(row => keys[row]!, StringComparer.Ordinal)
                .ToDictionary(key => key.Key, key => new Earlier([.. key.Select(row => new Held(rows.Rows[row].Place, Error(row)))], windowed: false), StringComparer.Ordinal);
            double?[][] made = [new double?[count]];

            for (var row = 0; row < count; row++)
            {
                reading.Read(keys[row] is { } key ? earlier.GetValueOrDefault(key) : null, new EarlierAsked(row, places[row], double.NaN), made);
                corrected[row][column] += made[0][row] ?? 0;
            }
        }

        return corrected;
    }

    // The place the earlier rows a row reads lie before: its own, or the distance before it in the first order column, that place read too.
    private double[] Before(double[] place) => Distance > 0 ? [Math.BitIncrement(place[0] - Distance), .. place[1..]] : place;
}

/// <summary>What a correction reads of the earlier errors of a key: one number to move an answer by.</summary>
public enum CorrectionSummary
{
    /// <summary>Their mean, pulled towards no correction by the step's weight.</summary>
    Mean,

    /// <summary>Their median, which takes no weight.</summary>
    Median,
}

/// <summary>Rows a model answered together, as a correction reads them.</summary>
/// <param name="Actual">Each row's answers in their own units; not a number where a row holds none.</param>
/// <param name="Predicted">What the model said for each row, in the same units.</param>
/// <param name="Rows">Each row as it was read, which says its key and its place in the order.</param>
internal readonly record struct AnsweredTogether(IReadOnlyList<double[]> Actual, IReadOnlyList<double[]> Predicted, IReadOnlyList<RowAsRead> Rows);
