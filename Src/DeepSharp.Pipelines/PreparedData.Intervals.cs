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
}
