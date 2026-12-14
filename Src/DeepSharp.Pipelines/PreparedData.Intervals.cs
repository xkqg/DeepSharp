// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class PreparedData
{
    /// <summary>The interval a model's predictions for the calibration rows allow, at a level: split conformal prediction.</summary>
    /// <param name="calibration">What the model predicted for the rows the pipeline set aside to calibrate on, as <see cref="Measure"/> takes predictions: in the units the answers were handed over in.</param>
    /// <param name="alpha">The share of rows allowed to land outside the margin: above nothing and below one. Required.</param>
    /// <returns>A margin for each answer, in its own units.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The level is not above nothing and below one.</exception>
    /// <exception cref="InvalidOperationException">The pipeline sets no rows aside; its answers are classes; or the rows hold no margin that keeps the promise.</exception>
    /// <exception cref="ArgumentException">The predictions are not for the calibration rows, or not one for each of them.</exception>
    /// <remarks>
    /// The margin is the ⌈(n+1)(1−α)⌉-th smallest of the errors on the n calibration rows, in the answer's own units — the errors are
    /// worked out after each prediction has come back through the way back. A row the model has not seen then lands within the
    /// margin of what the model says with a chance of at least 1−α, whatever the model is, as long as the rows are exchangeable with
    /// the calibration rows. It says nothing of any one row, and a series whose later rows differ from its earlier ones breaks the
    /// promise it rests on.
    /// </remarks>
    public ConformalInterval IntervalOf(PartPredictions calibration, double alpha) =>
        Conformal.Of([new MemberPredictions(this, [calibration])], Blend.Average, alpha);

    /// <summary>The interval several members\' predictions for the calibration rows allow, once combined, at a level.</summary>
    /// <param name="members">What each member predicted for the calibration rows, in the units the answers were handed over in. At least one.</param>
    /// <param name="blend">How the members\' answers become one.</param>
    /// <param name="alpha">The share of rows allowed to land outside the margin: above nothing and below one. Required.</param>
    /// <returns>A margin for each answer, in its own units, of the combined answer.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The level is not above nothing and below one.</exception>
    /// <exception cref="InvalidOperationException">As <see cref="IntervalOf(PartPredictions, double)"/> refuses; or the members vote on answers that are amounts.</exception>
    /// <exception cref="ArgumentException">As <see cref="IntervalOf(PartPredictions, double)"/> refuses, or there are no members.</exception>
    /// <remarks>Each member comes back into the answer\'s own units first and the errors are those of what they say together.</remarks>
    public ConformalInterval IntervalOf(IReadOnlyList<PartPredictions> members, Blend blend, double alpha)
    {
        ArgumentNullException.ThrowIfNull(members);

        blend.ThrowIfVotedOnAmounts([this]);

        return Conformal.Of([.. members.Select(member => new MemberPredictions(this, [member]))], blend, alpha);
    }

    /// <summary>What a model said for the rows of one part, in the answer's own units, moved by the pipeline's correction.</summary>
    /// <param name="part">The part: a training row reads nothing, for the model learned from it.</param>
    /// <param name="actual">The rows' answers in their own units.</param>
    /// <param name="predicted">What the model said for them, in the same units.</param>
    /// <param name="readAt">Where each row was read, from nought.</param>
    /// <returns>What was said, moved; the very list handed in where the pipeline declares no correction or the part is the training rows.</returns>
    internal IReadOnlyList<double[]> Corrected(Part part, IReadOnlyList<double[]> actual, IReadOnlyList<double[]> predicted, IReadOnlyList<int> readAt) =>
        Declaration.Correction is { } correction && !part.IsLearnedFrom
            ? correction.Corrected(new AnsweredTogether(actual, predicted, [.. readAt.Select(at => new RowAsRead(AsRead, at))]))
            : predicted;

    /// <summary>What a model answered for rows served to it, moved by the pipeline's correction: the rows handed in with their answer are the earlier rows it reads.</summary>
    /// <param name="answered">The answers in their own units, and what was served.</param>
    /// <param name="rows">The rows that were handed in to be served, in the order they were handed in.</param>
    /// <returns>The answers, moved; the very list handed in where the pipeline declares no correction.</returns>
    internal IReadOnlyList<double[]> Corrected(ServedAnswers answered, IRowSource rows)
    {
        if (Declaration.Correction is not { } correction)
        {
            return answered.Answers;
        }

        var found = Found(answered.Served, rows);

        return correction.Corrected(new AnsweredTogether(Back(answered.Served.Answers!, found), answered.Answers, found));
    }
}
