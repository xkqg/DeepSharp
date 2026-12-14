// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>
/// How far from what a model says an answer is likely to land, worked out by split conformal prediction on rows the model was
/// neither fitted nor chosen on: one margin for each answer, in the answer's own units.
/// </summary>
/// <param name="Alpha">The share of rows the promise allows to land outside: nine in ten is an alpha of a tenth.</param>
/// <param name="Rows">How many calibration rows the margins were worked out from.</param>
/// <param name="Margins">For each answer, the margin on either side of what the model says, in the answer's own units.</param>
/// <remarks>
/// The margin of an answer is the ⌈(n+1)(1−α)⌉-th smallest of the errors the model made on the n calibration rows, so a row the model
/// has not seen lands within it with a chance of at least 1−α, whatever the model is — a network, an ensemble, a tree — provided the
/// rows are exchangeable with the calibration rows. The width is the same on every row: the guarantee holds on average over rows, and
/// says nothing of any one of them. A series whose later rows differ from its earlier ones breaks the promise it rests on; this
/// holds the exchangeable case only.
/// </remarks>
public sealed record ConformalInterval(double Alpha, int Rows, IReadOnlyList<double> Margins)
{
    private const string AlphaKey = "alpha";
    private const string RowsKey = "rows";
    private const string MarginsKey = "margins";

    /// <summary>Writes the interval as an object: its level, the rows it was worked out from and its margins.</summary>
    /// <param name="writer">Where it is written.</param>
    public void WriteTo(Utf8JsonWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);

        writer.WriteStartObject();
        writer.WriteNumber(AlphaKey, Alpha);
        writer.WriteNumber(RowsKey, Rows);
        writer.WriteStartArray(MarginsKey);

        foreach (var margin in Margins)
        {
            writer.WriteNumberValue(margin);
        }

        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    /// <summary>The ends of an interval around each of some answers: the answers less the margin and plus it.</summary>
    /// <param name="answers">For each row, a number for each answer, in the answer\'s own units.</param>
    /// <returns>The lower and the upper end of each answer of each row.</returns>
    /// <exception cref="ArgumentException">A row has not one number for each margin.</exception>
    public IntervalEnds Around(IReadOnlyList<double[]> answers)
    {
        ArgumentNullException.ThrowIfNull(answers);

        if (answers.Any(row => row.Length != Margins.Count))
        {
            throw new ArgumentException($"An interval has a margin for each of {Margins.Count} answers, and a row has another number of them.", nameof(answers));
        }

        return new IntervalEnds(
            [.. answers.Select(row => row.Select((answer, column) => answer - Margins[column]).ToArray())],
            [.. answers.Select(row => row.Select((answer, column) => answer + Margins[column]).ToArray())]);
    }

    /// <summary>
    /// Works out the margin a set of errors allows at a level, outside any pipeline: the caller's own kind of row, the
    /// caller's own derived number, the caller's own errors on rows nothing was fitted or chosen on.
    /// </summary>
    /// <param name="errors">The absolute error on each of those rows.</param>
    /// <param name="alpha">The share of rows allowed to land outside.</param>
    /// <returns>The interval, with one margin.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The level is not above nothing and below one.</exception>
    /// <exception cref="ArgumentException">There are no errors, or one of them is not a finite number of nought or more.</exception>
    /// <exception cref="InvalidOperationException">The rows hold no margin that keeps the promise.</exception>
    public static ConformalInterval FromErrors(IReadOnlyList<double> errors, double alpha)
    {
        ArgumentNullException.ThrowIfNull(errors);

        if (!(alpha > 0 && alpha < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "A level is the share of rows allowed to land outside the margin: above nothing and below one.");
        }

        if (errors.Count == 0)
        {
            throw new ArgumentException("A margin is worked out from at least one error.", nameof(errors));
        }

        foreach (var error in errors)
        {
            if (!double.IsFinite(error) || error < 0)
            {
                throw new ArgumentException(
                    string.Create(CultureInfo.InvariantCulture, $"An error is a finite number that is nought or more, and {error} is none."), nameof(errors));
            }
        }

        return new ConformalInterval(alpha, errors.Count, [RankOrderMargin([.. errors], alpha)]);
    }

    // The rank-order statistic split conformal prediction rests on: the ceiled (n+1)(1-alpha)-th smallest of n errors,
    // refused where fewer rows hold none that keeps the promise. Shared by FromErrors above and Conformal.Of below, so
    // the one rule is worked out in the one place.
    internal static double RankOrderMargin(double[] errors, double alpha)
    {
        var rows = errors.Length;
        var rank = (int)Math.Ceiling(((rows + 1) * (1 - alpha)) - 1e-9);

        if (rank > rows)
        {
            throw new InvalidOperationException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"{rows} rows hold no margin that keeps a promise of {1 - alpha:0.####} at the level {alpha:0.####}: it takes {Math.Ceiling((1 / alpha) - 1e-9) - 1:0} rows, each as likely to be the one that lands outside. Hand in more rows, or ask for a wider level."));
        }

        Array.Sort(errors);

        return errors[rank - 1];
    }

    /// <summary>Reads an interval back from the object <see cref="WriteTo"/> writes.</summary>
    /// <param name="element">The object.</param>
    /// <returns>The interval.</returns>
    /// <exception cref="FormatException">It is no object, names a key the interval has not, or its level, rows or margins are not what an interval holds.</exception>
    public static ConformalInterval ReadFrom(JsonElement element)
    {
        if (element.ValueKind != JsonValueKind.Object)
        {
            throw new FormatException("An interval is one object: its level, the rows it was worked out from and its margins.");
        }

        foreach (var property in element.EnumerateObject())
        {
            if (property.Name is not (AlphaKey or RowsKey or MarginsKey))
            {
                throw new FormatException($"An interval has no '{property.Name}': it holds '{AlphaKey}', '{RowsKey}' and '{MarginsKey}'.");
            }
        }

        var alpha = element.TryGetProperty(AlphaKey, out var level) && level.ValueKind == JsonValueKind.Number && level.TryGetDouble(out var shared) && shared > 0 && shared < 1
            ? shared
            : throw new FormatException($"An interval names its level as a number above nothing and below one, under '{AlphaKey}'.");
        var rows = element.TryGetProperty(RowsKey, out var counted) && counted.ValueKind == JsonValueKind.Number && counted.TryGetInt32(out var count) && count > 0
            ? count
            : throw new FormatException($"An interval names the rows it was worked out from as a whole number above nothing, under '{RowsKey}'.");

        if (!element.TryGetProperty(MarginsKey, out var list) || list.ValueKind != JsonValueKind.Array || list.GetArrayLength() == 0)
        {
            throw new FormatException($"An interval names a margin for each answer as a list of numbers, under '{MarginsKey}'.");
        }

        double[] margins =
        [
            .. list.EnumerateArray().Select(value =>
                value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out var margin) && double.IsFinite(margin) && margin >= 0
                    ? margin
                    : throw new FormatException($"A margin is a number that is nought or more, and '{value.GetRawText()}' is none.")),
        ];

        return new ConformalInterval(alpha, rows, margins);
    }
}

/// <summary>The ends of an interval around some answers.</summary>
/// <param name="Lower">For each row, each answer less its margin.</param>
/// <param name="Upper">For each row, each answer plus its margin.</param>
public readonly record struct IntervalEnds(IReadOnlyList<double[]> Lower, IReadOnlyList<double[]> Upper);

/// <summary>Split conformal prediction: the margin the errors on rows set aside to calibrate on allow.</summary>
internal static class Conformal
{
    /// <summary>The interval of models that answer behind their pipelines, each asked for the rows its pipeline set aside to calibrate on.</summary>
    /// <param name="models">How each model answers behind its pipeline: one, or the members of an ensemble.</param>
    /// <param name="predicted">What the model at a place predicts for a batch its pipeline handed over.</param>
    /// <param name="blend">How several models' answers become one.</param>
    /// <param name="alpha">The share of rows allowed to land outside.</param>
    /// <returns>The interval of their answers, corrected where the first pipeline declares a correction.</returns>
    /// <remarks>The one place a model of any kind is asked for its calibration rows: a network, an ensemble's members and a trainer from ML.NET alike.</remarks>
    public static ConformalInterval Of(IReadOnlyList<ServedAnswer> models, Func<int, Batch, PartPredictions> predicted, Blend blend, double alpha) =>
        Of([.. models.Select((model, at) => new MemberPredictions(model.Prepared, [predicted(at, model.Prepared.Batch(Part.Calibration, model.Needs))]))], blend, alpha);

    /// <summary>The interval a model's predictions for the calibration rows allow, at a level.</summary>
    /// <param name="members">
    /// For each model, the run of the pipeline it was trained behind, which set rows aside to calibrate on, and what it predicted for
    /// them in the units its pipeline handed them over in: one, or several that are combined once each has come back through its own.
    /// </param>
    /// <param name="blend">How several members' answers become one.</param>
    /// <param name="alpha">The share of rows allowed to land outside.</param>
    /// <returns>The interval.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The level is not above nothing and below one.</exception>
    /// <exception cref="InvalidOperationException">
    /// The run sets no rows aside; its answers are classes; or the rows hold no margin that keeps the promise.
    /// </exception>
    /// <exception cref="ArgumentException">The predictions are not for the calibration rows, or not one for each of them, or come back as no number.</exception>
    /// <exception cref="InvalidOperationException">Members' pipelines set other rows aside to calibrate on: named, with the row.</exception>
    public static ConformalInterval Of(IReadOnlyList<MemberPredictions> members, Blend blend, double alpha)
    {
        if (!(alpha > 0 && alpha < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "A level is the share of rows allowed to land outside the margin: above nothing and below one.");
        }

        var calibrated = members.Count > 0 ? members[0] : throw new ArgumentException("An interval is worked out from what at least one model predicted for the calibration rows.", nameof(members));
        var prepared = calibrated.Prepared;

        prepared.RequireRows();

        var output = prepared.Declaration.Output ?? throw new InvalidOperationException(
            "This pipeline names no answer, so there is nothing to put an interval around: declare its output.");
        var answers = prepared.AnswersInOriginalUnits(Part.Calibration);
        var actual = answers.Answers;
        var calibration = calibrated.Parts[0];

        if (calibration.Batch is not { Part: Part.Calibration, Keys: not null })
        {
            throw new ArgumentException(
                "These predictions were not made for the calibration rows: an interval is worked out from the errors on rows nothing was fitted or chosen on, and no other rows' errors say what those would be.",
                nameof(calibration));
        }

        foreach (var each in members)
        {
            Measurement.ThrowIfOtherRows(Part.Calibration, each.Prepared.KeysOf(Part.Calibration), each.Parts[0].Batch.Keys ?? []);
        }

        IReadOnlyList<PreparedData> pipelines = [.. members.Select(each => each.Prepared)];

        pipelines.ThrowIfTheyMeasureApart(Part.Calibration);

        var predicted = prepared.Corrected(Part.Calibration, actual, blend.CombinedBack(members, Part.Calibration, output.Ones), answers.ReadAt);

        if (actual.All(row => row.All(value => value is 0 or 1)))
        {
            throw new InvalidOperationException(
                $"The answers '{string.Join("', '", output.Answers)}' are all nought or one on the calibration rows: they are classes, and a class has a chance, not a width. Give an interval to an amount.");
        }

        var rows = actual.Count;
        double[] margins = new double[output.Answers.Count];

        for (var column = 0; column < margins.Length; column++)
        {
            var errors = new double[rows];

            for (var row = 0; row < rows; row++)
            {
                errors[row] = Math.Abs(actual[row][column] - predicted[row][column]);

                if (!double.IsFinite(errors[row]))
                {
                    throw new ArgumentException(
                        string.Create(CultureInfo.InvariantCulture, $"The prediction for '{output.Answers[column]}' of calibration row {row + 1} comes back as {predicted[row][column]}, which is not a finite number, and no margin is worked out from it."),
                        nameof(calibration));
                }
            }

            margins[column] = ConformalInterval.RankOrderMargin(errors, alpha);
        }

        return new ConformalInterval(alpha, rows, margins);
    }
}
