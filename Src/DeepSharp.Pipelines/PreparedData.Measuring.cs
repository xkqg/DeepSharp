// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class PreparedData
{
    /// <summary>
    /// Measures what a model predicted by this pipeline's report: on each part it names, in the answer's own units, each
    /// measure beside the same measure of predicting the training rows' average answer.
    /// </summary>
    /// <param name="predictions">
    /// For every part the report names, what the model predicted for the batch <see cref="Handover.Batch(PreparedData, Part, Needs)"/>
    /// handed over for it: one row of predictions per row, in the batch's order, in the units the answers were handed over in.
    /// </param>
    /// <returns>The measures, part by part and measure by measure in the order the report names them.</returns>
    /// <exception cref="InvalidOperationException">
    /// The pipeline declares no report; it holds no rows, as one read from its file holds none; a part it names holds no rows,
    /// or the training part holds none; R² is asked of a part of one row; or, where the report counts classes, a row's answer
    /// is neither nought nor one, or holds another number of ones than its output says.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// A part the report names has no predictions, or two sets; predictions are for a part it does not name, for a batch the
    /// pipeline did not hand over, or for other rows or another order than the part's; there is not one prediction per row
    /// and per answer; a prediction comes back as a number that is not finite; or what the predictions say is unfamiliar is
    /// not said of one row each.
    /// </exception>
    /// <remarks>
    /// The predictions and the answers they are compared with both come back through the way back, because in the units
    /// they were handed over in every error is small and every model looks excellent. Beside each measure stands what
    /// predicting, for every row, the average of the training rows' answers measures — brought back and measured the same
    /// way — so no number stands alone; and beside a part's rows, when the predictions say it, how many of them the model
    /// learned nothing about (<see cref="PartPredictions.Unfamiliar"/>). What is measured is output, kept with whatever
    /// measured it and never written into the pipeline's file. Only the rows' keys and answers are read, never the features a
    /// learner was handed, so a learner handed each category as its place is measured on the same rows as any other.
    /// </remarks>
    public Measures Measure(IReadOnlyList<PartPredictions> predictions)
    {
        ArgumentNullException.ThrowIfNull(predictions);

        return Measurement.Of(this, predictions);
    }

    /// <summary>The parts this pipeline's report names, each once, in the order it names them; none when it declares no report.</summary>
    /// <returns>The parts.</returns>
    internal IReadOnlyList<Part> ReportedParts() => [.. Declaration.Report?.Parts.Distinct() ?? []];

    /// <summary>Measures what a model predicted for each part the report names, asking for the predictions of each part once.</summary>
    /// <param name="predicted">What the model predicted for one part.</param>
    /// <returns>The measures, as <see cref="Measure"/> takes them.</returns>
    internal Measures MeasureEach(Func<Part, PartPredictions> predicted) => Measure([.. ReportedParts().Select(predicted)]);

    /// <summary>
    /// Measures again, by this pipeline's report and on this run, what a model predicted for the parts the report names,
    /// handed over as the text <see cref="Measures.PredictionsToJson"/> writes.
    /// </summary>
    /// <param name="predictions">
    /// The text: for each part, the key of each row, what was predicted for it in the units the answers were handed over in,
    /// and what the model said it learned nothing about.
    /// </param>
    /// <returns>The measures, part by part and measure by measure in the order the report names them.</returns>
    /// <exception cref="InvalidOperationException">
    /// As <see cref="Measure"/> refuses: the pipeline declares no report, a part holds no rows, R² of one row, or answers
    /// that are not the classes the report counts.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// The text is not what <see cref="Measures.PredictionsToJson"/> writes, or a newer DeepSharp wrote it; the predictions
    /// answer other answers than this pipeline's output names; they were made behind another fit than this one, behind a
    /// pipeline of a version of the pipeline file no comparison knows, or behind a run that took a step this run left out; or,
    /// as <see cref="Measure"/> refuses them, they are for other rows than this run's parts hand over — known by the rows'
    /// keys — or in another order, or are not one for each row and answer.
    /// </exception>
    /// <remarks>
    /// This is how predictions made where this library's types are other types — a notebook's C# cell — are measured where
    /// they are shown: the one measurement <see cref="Measure"/> makes, on the run that reads the text, and only beside the
    /// very fit they were made behind. That is judged as a network's file is held to its pipeline: both pipelines through one
    /// writer, the version each names left out (<see cref="PipelineText"/>), so predictions made behind other steps, or behind
    /// numbers learned from other rows — a feature scaled another way, or the answer — are refused before anything is
    /// measured, as are those of another output, by the names of its answers. Predictions made behind a run for a learner
    /// that left steps out (<see cref="Pipeline.RunFor(Needs)"/>) say which, and are measured again on a run of every step of
    /// the same declaration, which learned all they were made behind, as well as on the very run they were made behind.
    /// </remarks>
    public Measures MeasureAgain(string predictions)
    {
        ArgumentNullException.ThrowIfNull(predictions);

        var written = WrittenPredictions.FromJson(predictions);

        if (Declaration.Output is { } output && !output.Answers.SequenceEqual(written.Answers))
        {
            throw new ArgumentException(
                $"These predictions answer {written.Answers.Quoted()}, and this pipeline answers {output.Answers.Quoted()}: they were made for another pipeline's output.",
                nameof(predictions));
        }

        written.Behind.ThrowIfNotBehind(this);

        return Measurement.Of(this, [.. written.Parts.Select(part => part.ToPartPredictions())]);
    }

    /// <summary>
    /// Measures several members' predictions as one ensemble, and each member alone, by this pipeline's report: every member is
    /// brought back into the answer's own units first, and the ensemble is combined there.
    /// </summary>
    /// <param name="members">
    /// For each member, what it predicted for every part the report names, as <see cref="Measure"/> takes one member's: in the
    /// units the answers were handed over in. At least two.
    /// </param>
    /// <param name="blend">How the members' answers become one: averaged, unless said.</param>
    /// <param name="interval">The interval the ensemble was given, so the report's coverage and width are measured of it; none, and they are left out.</param>
    /// <returns>The ensemble's measures beside each member's, on the very same rows.</returns>
    /// <exception cref="ArgumentException">There are fewer than two members; or a member's predictions are refused as <see cref="Measure"/> refuses them.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The blend is none of the blends.</exception>
    /// <exception cref="InvalidOperationException">As <see cref="Measure"/> refuses; or the members vote on answers that are amounts.</exception>
    /// <remarks>
    /// A way back is not a straight line — a log is undone by an exponential, and the mean of exponentials is not the exponential
    /// of the mean — so the members meet in the answer's own units and not before. An ensemble's measures hold what the members
    /// said together, which no one text holds: each member's measures cross as text, the ensemble's do not.
    /// </remarks>
    public EnsembleMeasures MeasureEnsemble(IReadOnlyList<IReadOnlyList<PartPredictions>> members, Blend blend = Blend.Average, ConformalInterval? interval = null)
    {
        ArgumentNullException.ThrowIfNull(members);

        blend.ThrowIfVotedOnAmounts([this]);

        return Measurement.OfEnsemble([.. members.Select(member => new MemberPredictions(this, member))], blend, interval, EnsembleValidation.Alike);
    }
}
