// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

/// <summary>
/// Measuring one run's predictions by its report: each part it names, brought back into the answer's units and measured
/// beside the training rows' average answer.
/// </summary>
internal sealed class Measurement
{
    private readonly PreparedData _prepared;
    private readonly INamesTheMeasures _report;
    private readonly INamesTheAnswer _output;
    private readonly double[] _average;

    private Measurement(PreparedData prepared, INamesTheMeasures report, INamesTheAnswer output, double[] average)
    {
        _prepared = prepared;
        _report = report;
        _output = output;
        _average = average;
        Metrics = report.Metrics;
    }

    // The measures taken: those the report names, but for the coverage and width of an interval when the model gave none.
    private IReadOnlyList<Metric> Metrics { get; init; }

    // The interval an ensemble measured here was given, whose margins every part it measures is measured with; nothing for none.
    private ConformalInterval? Interval { get; init; }

    // Which validation rows an ensemble measured here is measured on together.
    private EnsembleValidation Validation { get; init; }

    /// <summary>The measures of these predictions, as the pipeline's report declares them.</summary>
    /// <param name="prepared">The run.</param>
    /// <param name="predictions">What a model predicted, for each part the report names.</param>
    /// <returns>The measures.</returns>
    public static Measures Of(PreparedData prepared, IReadOnlyList<PartPredictions> predictions)
    {
        var report = prepared.Declaration.Report ?? throw new InvalidOperationException(
            "This pipeline declares no report, so nothing says what a model is measured by: declare one below its output, with evidence.report.");

        prepared.RequireRows();

        var given = Given(report, predictions);
        var margined = ThrowIfSomeAreMarginedAndSomeAreNot(given);

        // A report stands below an output: the declaration refuses one that does not.
        var output = prepared.Declaration.Output!;
        var measurement = new Measurement(prepared, report, output, Average(prepared)) { Metrics = EffectiveMetrics(report, margined) };

        return new Measures(
            new ReportedAs(measurement.Metrics, report.Shown),
            prepared,
            [.. report.Parts.Select(part => measurement.On(part, given[part]))],
            [.. prepared.ReportedParts().Select(part => WrittenPart.Of(part, given[part]))]);
    }

    /// <summary>One measure of what a model predicted for one part, as a report that names that measure on that part alone takes it.</summary>
    /// <param name="prepared">The run.</param>
    /// <param name="metric">The measure: one that is a number.</param>
    /// <param name="predictions">What the model predicted for the rows the part hands over.</param>
    /// <returns>The measure.</returns>
    internal static double Of(PreparedData prepared, Metric metric, PartPredictions predictions)
    {
        var part = predictions.Batch.Part!.Value;
        var measurement = new Measurement(prepared, new ReportStep([metric], [part], [Shown.Numbers]), prepared.Declaration.Output!, Average(prepared)) { Metrics = [metric] };

        return measurement.On(part, predictions).Values[0].Value;
    }

    /// <summary>The measures of several members' predictions combined, beside each member's own.</summary>
    /// <param name="members">Each member's pipeline, and what it predicted for each part the first member's report names.</param>
    /// <param name="blend">How the members' answers become one.</param>
    /// <param name="interval">The interval the ensemble was given, when it has one.</param>
    /// <param name="validation">Which validation rows the members are measured on together.</param>
    /// <returns>The ensemble's measures and each member's.</returns>
    /// <exception cref="InvalidOperationException">
    /// Members set the rows of a part apart; members across folds hold a fold's row out that another member did not learn; or the
    /// report of members across folds measures the training rows, which are no row every member learned from.
    /// </exception>
    /// <remarks>
    /// Each member is measured alone by its own pipeline's report, on its own rows; the ensemble by the first member's report, on
    /// the rows of each part every member set aside alike, each member's answers brought back through its own pipeline and put in
    /// the first member's order of rows before they meet. Members across folds are measured on validation out of fold: each row
    /// answered by the one member that held it out, the folds joined one after another.
    /// </remarks>
    public static EnsembleMeasures OfEnsemble(IReadOnlyList<MemberPredictions> members, Blend blend, ConformalInterval? interval, EnsembleValidation validation)
    {
        blend.ThrowIfUndefined();
        members.ThrowIfFewerThanTwo("members", "measure one model's predictions with Measure", nameof(members));

        var prepared = members[0].Prepared;
        var report = prepared.Declaration.Report!;

        if (validation == EnsembleValidation.OutOfFold && report.Parts.Contains(Part.Train))
        {
            throw new InvalidOperationException(
                "Each member of an ensemble across folds learned from other rows, so no training row is every member's, and the report measures 'train': "
                + "measure the ensemble on 'validation', where each row is answered by the one member that held it out, and on 'test'.");
        }

        // Every member is measured alone first, which holds its predictions to the part's own rows in their order.
        Measures[] alone = [.. members.Select(member => Of(member.Prepared, member.Parts))];
        var measurement = new Measurement(prepared, report, prepared.Declaration.Output!, Average(prepared))
        {
            Metrics = EffectiveMetrics(report, interval is not null),
            Interval = interval,
            Validation = validation,
        };

        return new EnsembleMeasures(measurement.Together(members, blend), alone, blend);
    }

    /// <summary>One measure of several members' answers for their validation rows together, as a joint fit's judge takes it.</summary>
    /// <param name="members">Each member's pipeline, and what it predicted for its validation rows.</param>
    /// <param name="metric">The measure: one that is a number.</param>
    /// <param name="validation">The rows every member set aside alike, their answers averaged; or each member's own fold, answered by it alone.</param>
    /// <returns>The measure.</returns>
    internal static double Of(IReadOnlyList<MemberPredictions> members, Metric metric, EnsembleValidation validation)
    {
        var first = members[0].Prepared;
        var measurement = new Measurement(first, new ReportStep([metric], [Part.Validation], [Shown.Numbers]), first.Declaration.Output!, Average(first))
        {
            Metrics = [metric],
            Validation = validation,
        };

        return measurement.Together(members, Blend.Average).Parts[0].Values[0].Value;
    }

    // The measures of several members' answers by this measurement's report: each part on the rows every member set aside alike,
    // their answers combined there in the answer's own units; validation, for members across folds, out of fold.
    private Measures Together(IReadOnlyList<MemberPredictions> members, Blend blend)
    {
        IReadOnlyList<PreparedData> pipelines = [.. members.Select(member => member.Prepared)];
        var given = members.Select(member => Given(_report, member.Parts)).ToArray();

        PartMeasures OnPart(Part part)
        {
            if (part == Part.Validation && Validation == EnsembleValidation.OutOfFold)
            {
                pipelines.ThrowIfNotOutOfFold();

                return MeasuresOf(part, AnsweredRows.Joined([.. members.Select((member, at) => Alike(member.Prepared).Rows(part, given[at][part] with { Margins = Interval?.Margins }))]));
            }

            pipelines.ThrowIfTheyMeasureApart(part);

            return On(part, given[0][part] with { Margins = Interval?.Margins }, () => blend.CombinedBack(members, part, _output.Ones));
        }

        return new Measures(new ReportedAs(Metrics, _report.Shown), _prepared, [.. _report.Parts.Select(OnPart)], null);
    }

    // The same measurement of another member's run: its rows measured beside its own training rows' average.
    private Measurement Alike(PreparedData prepared) => new(prepared, _report, _output, Average(prepared)) { Metrics = Metrics, Interval = Interval };

    // The report\'s measures, but for an interval\'s when the predictions came with no margins.
    private static IReadOnlyList<Metric> EffectiveMetrics(INamesTheMeasures report, bool margined) =>
        margined ? report.Metrics : [.. report.Metrics.Where(metric => !metric.MeasuresAnInterval())];

    // Margins for every part the report measures, or for none: the numbers of one part would stand beside another\'s that has none.
    private static bool ThrowIfSomeAreMarginedAndSomeAreNot(Dictionary<Part, PartPredictions> given)
    {
        var margined = given.Values.Count(each => each.Margins is not null);

        if (margined != 0 && margined != given.Count)
        {
            throw new ArgumentException(
                "Some of these predictions come with margins and some do not: an interval is given for every part the report measures, or for none, or the parts are measured by other measures.",
                "predictions");
        }

        return margined != 0;
    }

    // One margin for each answer, none below nought: what an interval holds on either side of a prediction.
    private void ThrowIfBadMargins(IReadOnlyList<double> margins)
    {
        if (margins.Count != _output.Answers.Count || margins.Any(margin => !double.IsFinite(margin) || margin < 0))
        {
            throw new ArgumentException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"The margins are one number for each of the {_output.Answers.Count} answers, each nought or more, as an interval's half-width is: {margins.Count} were given."),
                "predictions");
        }
    }

    // The predictions by the part they were made for: one set for every part the report names, and for none else.
    private static Dictionary<Part, PartPredictions> Given(INamesTheMeasures report, IReadOnlyList<PartPredictions> predictions)
    {
        var given = new Dictionary<Part, PartPredictions>();

        foreach (var each in predictions)
        {
            if (each.Batch is not { Part: { } part, Keys: not null })
            {
                throw new ArgumentException(
                    "These predictions were made for a batch the pipeline did not hand over: it names no part, or no row by its key. Predict for what Batch hands over.",
                    nameof(predictions));
            }

            if (!report.Parts.Contains(part))
            {
                throw new ArgumentException(
                    $"These predictions are for '{Word(part)}', which the report does not measure: it measures {Words(report.Parts)}.", nameof(predictions));
            }

            if (!given.TryAdd(part, each))
            {
                throw new ArgumentException($"There are two sets of predictions for '{Word(part)}', and a part is measured once.", nameof(predictions));
            }
        }

        if (report.Parts.Where(part => !given.ContainsKey(part)).Distinct().ToArray() is [_, ..] missing)
        {
            throw new ArgumentException(
                $"The report measures {Words(missing)}, and there are no predictions for it: predict for what Batch hands over.", nameof(predictions));
        }

        return given;
    }

    // The average of the training rows' answers as they were handed over, each row by its weight: the prediction a measure
    // stands beside. Only the answers are read, never the features, whatever a learner was handed of them.
    private static double[] Average(PreparedData prepared)
    {
        var train = Handover.AnswersOf(prepared, Part.Train);

        if (train.Keys.Count == 0)
        {
            throw new InvalidOperationException(
                "The training part holds no rows, so there is no average of its answers for a model's measures to stand beside.");
        }

        var rows = new RowReduction(train.Keys.Count, train.Weights);

        return [.. Enumerable.Range(0, train.Names!.Count).Select(column => rows.Mean(row => train.Answers![row][column]))];
    }

    // The measures of one part: its rows' answers and keys, checked against the rows the predictions were made for, both
    // brought back into the answer's units, and measured beside the training rows' average brought back the same way.
    private PartMeasures On(Part part, PartPredictions given) => MeasuresOf(part, Rows(part, given));

    // The measures of one part, the predictions brought back into the answer's units by the given hand, in the order the part
    // hands its rows over: one model's own way back, or an ensemble's members' combined.
    private PartMeasures On(Part part, PartPredictions given, Func<IReadOnlyList<double[]>> predictedInOwnUnits) =>
        MeasuresOf(part, Rows(part, given, predictedInOwnUnits));

    // One part's rows answered by one model through its own way back.
    private AnsweredRows Rows(Part part, PartPredictions given) => Rows(part, given, () => _prepared.BackToOriginal(given.Predictions, part));

    // One part's rows answered: their answers and the predictions in the answer's units, checked against the rows the predictions
    // were made for, and the training rows' average brought back the same way beside them.
    private AnsweredRows Rows(Part part, PartPredictions given, Func<IReadOnlyList<double[]>> predictedInOwnUnits)
    {
        var handed = _prepared.AnswersInOriginalUnits(part);
        var rows = handed.Keys.Count;

        ThrowIfOtherRows(part, handed.Keys, given.Batch.Keys!);

        if (given.Unfamiliar is { } said && said.Count != rows)
        {
            throw new ArgumentException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"The predictions for '{Word(part)}' say what is unfamiliar of {said.Count} rows, and the part holds {rows}: say it of every row Batch hands over, in its order."),
                "predictions");
        }

        var inTheOrder = _output.InTheOrder();
        var margins = given.Margins;

        if (margins is not null)
        {
            ThrowIfBadMargins(margins);
        }

        var model = new Answered(handed.Answers, predictedInOwnUnits()) { InTheOrder = inTheOrder, Margins = margins, Weights = handed.Weights };
        var average = new Answered(model.Actual, _prepared.BackToOriginal([.. Enumerable.Repeat(_average, rows)], part)) { InTheOrder = inTheOrder, Margins = margins, Weights = handed.Weights };

        return new AnsweredRows(model, average, handed.ReadAt) { Unfamiliar = given.Unfamiliar?.Count(names => names.Count > 0) };
    }

    // The model's answers moved by the pipeline's correction, when it declares one: the answers measured are the ones served.
    private Answered Corrected(Part part, Answered model, int[] readAt) =>
        _prepared.Corrected(part, model.Actual, model.Predicted, readAt) is var corrected && ReferenceEquals(corrected, model.Predicted)
            ? model
            : new Answered(model.Actual, corrected) { InTheOrder = model.InTheOrder, Margins = model.Margins, Weights = model.Weights };

    // The measures of one part's rows answered, each checked to be measurable by the report's measures.
    private PartMeasures MeasuresOf(Part part, AnsweredRows answered)
    {
        var (model, average, readAt) = answered;
        var rows = model.Actual.Count;

        ThrowIfNotFinite(model.Predicted, readAt);

        model = Corrected(part, model, readAt);

        if (_report.Metrics.Any(MetricExtensions.CountsClasses))
        {
            ThrowIfNotClasses(model.Actual, readAt);
        }

        if (_report.Metrics.Any(MetricExtensions.ComparesShares))
        {
            ThrowIfNoShares(model.Actual, "answers", readAt);
            ThrowIfNoShares(model.Predicted, "prediction", readAt);
        }

        if (_report.Metrics.Contains(Metric.R2) && rows < 2)
        {
            throw new InvalidOperationException(
                $"R² compares a part's answers with their own mean, and '{Word(part)}' holds one row, whose mean is its answer: measure it with rmse or mae, or divide more rows into it.");
        }

        var ones = _output.Ones;

        ThrowIfUnmeasurable(part, model, readAt, ones);

        Measured[] values =
        [
            .. Metrics
                .Where(metric => metric != Metric.ConfusionMatrix)
                .Select(metric => new Measured(metric, model.Of(metric, ones), average.Of(metric, ones))),
        ];

        return new PartMeasures(
            part,
            model,
            values,
            _report.Metrics.Contains(Metric.ConfusionMatrix) ? model.Classes(ones).Confusions(average.Classes(ones), _output.Answers, ones) : [])
        {
            UnfamiliarRows = answered.Unfamiliar,
        };
    }

    // What the measures of 0.11.0 cannot be taken of: an answer of nought, which has no share to be an error of; a class every
    // row of the part holds alike, which leaves no curve to sweep; and chances of labels a row holds any number of, which
    // scikit-learn scores as one class of many, warning that they do not add up to one.
    private void ThrowIfUnmeasurable(Part part, Answered model, int[] readAt, int ones)
    {
        if (_report.Metrics.Contains(Metric.Mape))
        {
            for (var row = 0; row < model.Actual.Count; row++)
            {
                if (Array.IndexOf(model.Actual[row], 0.0) is var column and >= 0)
                {
                    throw new InvalidOperationException(
                        $"Row {RowIdentity.NumberAt(readAt[row])}: '{_output.Answers[column]}' is nought, and mape measures each error as a share of its answer, which nought has none of: "
                        + "scikit-learn divides by the smallest number above nought instead, which makes this row's error as large as a number gets. Measure it with mae or rmse.");
                }
            }
        }

        if (_report.Metrics.Contains(Metric.Auc) && Enumerable.Range(0, _output.Answers.Count).FirstOrDefault(model.OneClassIn, -1) is var alike and >= 0)
        {
            throw new InvalidOperationException(
                $"In '{Word(part)}', every row holds '{_output.Answers[alike]}' as {(Classed.IsHeld(model.Actual[0][alike]) ? "one" : "nought")}, and auc compares the chances given to rows "
                + "that hold a class with those given to rows that do not: with one class there is no curve to sweep, as scikit-learn says. Measure the part with more rows, or by f1.");
        }

        if (_report.Metrics.Contains(Metric.Brier) && _output.Answers.Count > 1 && ones != 1)
        {
            throw new InvalidOperationException(
                $"brier measures the chance of one answer, or the chances across labels of which a row holds one, and '{_output.Verb}' says a row holds any number of "
                + $"{_output.Answers.Quoted()}: scikit-learn takes each row for one class of many, warns that the chances do not add up to one, and gives a number that measures nothing these labels mean. Measure each label by auc.");
        }
    }

    // The part's rows in the order the part hands them over, known by their keys: anything else is measured against other rows.
    internal static void ThrowIfOtherRows(Part part, IReadOnlyList<RowKey> keys, IReadOnlyList<RowKey> given)
    {
        if (given.Count != keys.Count)
        {
            throw new ArgumentException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"The predictions for '{Word(part)}' were made for a batch of {given.Count} rows, and the part holds {keys.Count}: predict for every row Batch hands over, in its order."),
                "predictions");
        }

        var other = Enumerable.Range(0, keys.Count).FirstOrDefault(row => keys[row] != given[row], -1);

        if (other >= 0)
        {
            throw new ArgumentException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"The predictions for '{Word(part)}' were made for other rows than the part's, or in another order: row {other + 1} of their batch is not row {other + 1} of the part. Predict for the rows in the order Batch hands them over, or each is measured against another row's answer."),
                "predictions");
        }
    }

    private void ThrowIfNotFinite(IReadOnlyList<double[]> predicted, int[] readAt)
    {
        for (var row = 0; row < predicted.Count; row++)
        {
            for (var column = 0; column < predicted[row].Length; column++)
            {
                if (!double.IsFinite(predicted[row][column]))
                {
                    throw new ArgumentException(
                        string.Create(
                            CultureInfo.InvariantCulture,
                            $"Row {RowIdentity.NumberAt(readAt[row])}: the prediction for '{_output.Answers[column]}' comes back as {predicted[row][column]}, which is not a finite number, and nothing measures it."),
                        "predictions");
                }
            }
        }
    }

    // Where the report compares shares, a row is shares of its own total: nothing below nought, and something to divide by —
    // among the answers in the output's order too, for a measure that follows it.
    private void ThrowIfNoShares(IReadOnlyList<double[]> rows, string what, int[] readAt)
    {
        var measures = _report.Metrics.Where(MetricExtensions.ComparesShares).Listed();
        var ordered = _report.Metrics.Any(metric => metric.Family() == MetricFamily.OrderedShares);

        for (var row = 0; row < rows.Count; row++)
        {
            if (rows[row].FirstOrDefault(value => value < 0) is var below and < 0)
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Row {RowIdentity.NumberAt(readAt[row])}: its {what} hold {below}, below nought, and {measures} compare shares, none of which is below nought."));
            }

            if (rows[row].Sum() is 0 || (ordered && rows[row].Take(_output.InTheOrder()).Sum() is 0))
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Row {RowIdentity.NumberAt(readAt[row])}: its {what} add up to nought{(ordered ? " in the order" : string.Empty)}, so they are no shares of anything, and {measures} compare shares."));
            }
        }
    }

    // Where the report counts classes, every answer is nought or one, and a row holds as many ones as its output says.
    private void ThrowIfNotClasses(IReadOnlyList<double[]> actual, int[] readAt)
    {
        for (var row = 0; row < actual.Count; row++)
        {
            if (Classed.TryFindNoClass(actual[row], out var column))
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Row {RowIdentity.NumberAt(readAt[row])} of '{_output.Answers[column]}' is {actual[row][column]}, and the report counts classes, each nought or one, with {_report.Metrics.Where(MetricExtensions.CountsClasses).Listed()}: an amount is measured with rmse, mae or r2."));
            }

            var held = actual[row].Count(Classed.IsHeld);

            if (_output.Ones > 0 && held != _output.Ones)
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Row {RowIdentity.NumberAt(readAt[row])} holds {held} of {_output.Answers.Quoted()} as one, and '{_output.Verb}' says a row holds {_output.Ones}."));
            }
        }
    }

    private static string Word(Part part) => Vocabulary<Part>.WordFor(part, "parts");

    // The parts as a file writes them, each quoted: 'train', 'validation' and 'test'.
    private static string Words(IEnumerable<Part> parts)
    {
        var words = parts.Select(part => $"'{Word(part)}'").ToArray();

        return words.Length == 1 ? words[0] : $"{string.Join(", ", words[..^1])} and {words[^1]}";
    }

    /// <summary>One part's rows answered: by the model and by the training rows' average, and where each row was read.</summary>
    /// <param name="Model">The answers and what the model predicted, in the answer's units.</param>
    /// <param name="Average">The same answers, and the training rows' average answer for each.</param>
    /// <param name="ReadAt">Where each row was read, from nought.</param>
    private readonly record struct AnsweredRows(Answered Model, Answered Average, int[] ReadAt)
    {
        // How many rows the model said it was handed a value of that it learned nothing about; nothing when it said nothing of it.
        public int? Unfamiliar { get; init; }

        // Several parts' rows as one, one after another: the folds of members across folds, each answered by its own member.
        public static AnsweredRows Joined(IReadOnlyList<AnsweredRows> parts) =>
            new(Answered.Joined([.. parts.Select(part => part.Model)]), Answered.Joined([.. parts.Select(part => part.Average)]), [.. parts.SelectMany(part => part.ReadAt)])
            {
                Unfamiliar = parts[0].Unfamiliar is null ? null : parts.Sum(part => part.Unfamiliar),
            };
    }
}
