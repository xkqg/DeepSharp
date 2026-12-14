// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// What a model predicted for the rows of one part, with the batch those rows were handed over in.
/// </summary>
/// <param name="Batch">
/// The part as <see cref="Handover.Batch(PreparedData, Part, Needs)"/> handed it over: which part it is, and the key of each
/// row in its order.
/// </param>
/// <param name="Predictions">
/// One row of predictions for each row of the batch, in the batch's order, each with a number for every answer the output
/// names, in its order — in the units the answers were handed over in.
/// </param>
/// <remarks>
/// The batch is how a prediction finds the row it was made for. Predictions are measured only when the batch's keys are
/// the part's rows in the order the part hands them over: in any other order each would be measured against another
/// row's answer, and nothing about the numbers would say so.
/// </remarks>
public readonly record struct PartPredictions(Batch Batch, IReadOnlyList<double[]> Predictions)
{
    /// <summary>
    /// What the model says of each row, in the batch's order: the features it was handed a value of that it learned nothing
    /// about, named — empty for a row it knows. Nothing when the model says nothing of it.
    /// </summary>
    /// <remarks>
    /// The model is the one that knows: a network learns nothing about a feature its training rows held at one value, and
    /// says so of a row that moves it. The report counts the rows of each part that name any, beside its measures.
    /// </remarks>
    public IReadOnlyList<IReadOnlyList<string>>? Unfamiliar { get; init; }

    /// <summary>
    /// The margin the model gave each answer on either side of what it says, in the answer's own units: the half-width of its
    /// interval. Nothing when the model has none.
    /// </summary>
    /// <remarks>
    /// With it, a report that names <see cref="Metric.Coverage"/> or <see cref="Metric.Width"/> measures them; without it, they are
    /// left out of the numbers, for nothing says how wide an interval is. One for every part the report measures, or for none.
    /// </remarks>
    public IReadOnlyList<double>? Margins { get; init; }
}

/// <summary>One measure of one part, beside the same measure of predicting the training rows' average answer.</summary>
/// <param name="Metric">The measure.</param>
/// <param name="Value">What the model's predictions measured.</param>
/// <param name="Baseline">
/// What predicting, for every row, the average of the training rows' answers measured: scikit-learn's dummy model that
/// predicts the mean, and for classes the one that predicts each class's share; for shares, the training rows' average
/// shares.
/// </param>
public readonly record struct Measured(Metric Metric, double Value, double Baseline);

/// <summary>How the rows of one part fall between the classes they hold and the classes predicted for them.</summary>
/// <remarks>
/// A row of the matrix is a class held and a column a class predicted, each cell counting the rows. When a row holds
/// exactly one of the answers there is one matrix across them, its classes the answers' names; otherwise one for each
/// answer, its classes nought and one.
/// </remarks>
public sealed class Confusion
{
    internal Confusion(string? answer, IReadOnlyList<string> classes, IReadOnlyList<int[]> counts, IReadOnlyList<int[]> baseline)
    {
        Answer = answer;
        Classes = classes;
        Counts = counts;
        Baseline = baseline;
    }

    /// <summary>The answer a matrix of nought and one counts; nothing for a matrix whose classes are the answers themselves.</summary>
    public string? Answer { get; }

    /// <summary>The classes, in order: the rows of the matrix and its columns alike.</summary>
    public IReadOnlyList<string> Classes { get; }

    /// <summary>For each class held, a row, how many of the rows holding it were predicted as each class, a column.</summary>
    public IReadOnlyList<int[]> Counts { get; }

    /// <summary>The same counts for predicting, for every row, the average of the training rows' answers.</summary>
    public IReadOnlyList<int[]> Baseline { get; }
}

/// <summary>What one part measured, measure by measure, and the rows it was measured on.</summary>
public sealed class PartMeasures
{
    internal PartMeasures(Part part, Answered rows, IReadOnlyList<Measured> values, IReadOnlyList<Confusion> confusions)
    {
        Part = part;
        Actual = rows.Actual;
        Predicted = rows.Predicted;
        Values = values;
        Confusions = confusions;
    }

    /// <summary>The part.</summary>
    public Part Part { get; }

    /// <summary>How many rows it was measured on.</summary>
    public int Rows => Actual.Count;

    /// <summary>
    /// How many of them the model said it was handed a value of that it learned nothing about, which it answered by nothing
    /// it learned; nothing when the predictions measured said nothing of it.
    /// </summary>
    public int? UnfamiliarRows { get; internal init; }

    /// <summary>
    /// Every measure the report names that is a number, in the order it names them, each beside the same measure of
    /// predicting the training rows' average answer.
    /// </summary>
    public IReadOnlyList<Measured> Values { get; }

    /// <summary>The confusion matrices, when the report names the confusion matrix; none otherwise.</summary>
    public IReadOnlyList<Confusion> Confusions { get; }

    /// <summary>Each row's answers in their own units, in the order the part hands its rows over.</summary>
    public IReadOnlyList<double[]> Actual { get; }

    /// <summary>What the model predicted for each row, brought back into the same units.</summary>
    public IReadOnlyList<double[]> Predicted { get; }
}

/// <summary>
/// The measures a trained model's predictions were held to, as its pipeline's report declared them: part by part, each in
/// the answer's own units and beside the same measure of predicting the training rows' average answer.
/// </summary>
/// <remarks>
/// Output, like every piece of evidence: kept with whatever measured it, and never written into the pipeline's file,
/// since the file is what is replayed. The numbers are all here, the rows' answers and predictions among them, for
/// whatever shows them to draw from; and what they were measured from crosses, as text, to wherever the same pipeline
/// runs (<see cref="PredictionsToJson"/>).
/// </remarks>
public sealed class Measures : Evidence
{
    // A report stands below an output, so the pipeline it was measured on names the answers: the declaration refuses one that
    // does not.
    internal Measures(ReportedAs report, PreparedData measuredOn, IReadOnlyList<PartMeasures> parts, IReadOnlyList<WrittenPart>? predicted)
    {
        Metrics = report.Metrics;
        Shown = report.Shown;
        Answers = measuredOn.Declaration.Output!.Answers;
        Parts = parts;
        Predicted = predicted;
        MeasuredOn = measuredOn;
    }

    /// <summary>The measures, in the order the report names them.</summary>
    public IReadOnlyList<Metric> Metrics { get; }

    /// <summary>How the report says they are shown.</summary>
    public IReadOnlyList<Shown> Shown { get; }

    /// <summary>The answers measured, in the order the output names them: what each number of a row's values stands for.</summary>
    public IReadOnlyList<string> Answers { get; }

    /// <summary>Each part measured, in the order the report names them.</summary>
    public IReadOnlyList<PartMeasures> Parts { get; }

    // What they were measured from: for each part the report names, once and in its order, the keys of its rows, what was
    // predicted for each and what the model said of each — none of the rows' numbers, which the text never carries.
    // An ensemble's measures hold none: they were taken from what several members said, which no single text holds.
    internal IReadOnlyList<WrittenPart>? Predicted { get; }

    // The run they were measured on: the fit the predictions were made behind, which their text names.
    private PreparedData MeasuredOn { get; }

    /// <summary>
    /// What these measures were taken from, as text: the fit the predictions were made behind; and for each part the report
    /// names, the key of each of its rows, what was predicted for each in the units the answers were handed over in, and —
    /// when the model said it — the features of each row it learned nothing about.
    /// </summary>
    /// <returns>The text, as one JSON object, which <see cref="PreparedData.MeasureAgain"/> measures again.</returns>
    /// <remarks>
    /// The way predictions cross to wherever the same pipeline runs, where the types of this library are other types even when
    /// their names are the same: a notebook's C# cell that trains a model hands it back to the notebook with
    /// <c>Variables.Set("deepsharp.predictions", trained.Measures!.PredictionsToJson())</c>, and the notebook's report block
    /// measures it on the notebook's own run and draws it. Only what the model gave crosses, with the fit it was made behind
    /// — its pipeline's <see cref="PipelineText.FitDigest"/>, the version of the pipeline file that names and, for a run made
    /// for a learner that left steps out, which it left out — so it is measured only beside that very fit, by the rule a
    /// network's file is held to its pipeline by, or on a run of every step of the same declaration; what it is measured
    /// against, and the way back to the answers' own units, are the run's that measures it.
    /// </remarks>
    /// <exception cref="InvalidOperationException">These are an ensemble's measures: what the members said together is no one text; each member's measures cross.</exception>
    public string PredictionsToJson() =>
        Predicted is { } written
            ? new WrittenPredictions(WrittenFit.Of(MeasuredOn), Answers, written).ToJson()
            : throw new InvalidOperationException(
                "These are the measures of an ensemble, taken from what its members said once each was brought back into the answer's own units, and no one text holds that: "
                + "what each member said crosses as text, from the member's own measures, EnsembleMeasures.Members[i].PredictionsToJson().");

    /// <inheritdoc />
    public override TResult Accept<TResult>(IEvidenceVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>How a report measured: the measures it took, which are those it names but for an interval's when the model had none, and how they are shown.</summary>
/// <param name="Metrics">The measures taken, in the order the report names them.</param>
/// <param name="Shown">How they are shown.</param>
internal readonly record struct ReportedAs(IReadOnlyList<Metric> Metrics, IReadOnlyList<Shown> Shown);
