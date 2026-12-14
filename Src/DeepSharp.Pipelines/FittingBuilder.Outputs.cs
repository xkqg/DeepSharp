// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class FittingBuilder
{
    /// <summary>Names the measures a trained model is held to, the parts they are taken on, and how they are shown.</summary>
    /// <param name="report">
    /// Says them: <c>report =&gt; report.Measure(Metric.Rmse, Metric.R2).On(Part.Validation, Part.Test).As(Shown.Numbers)</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">
    /// It names no measure, no part or no way of showing them, or a part other than training, validation and test.
    /// </exception>
    /// <exception cref="DeclarationException">
    /// No output stands above it, a report already does, or a measure that counts classes names an output whose answers
    /// are amounts.
    /// </exception>
    /// <remarks>
    /// Declared before any number exists, so every run is measured the same way. The run acts on nothing for it: the
    /// measures are taken once a model has predicted, by <see cref="PreparedData.Measure"/>.
    /// </remarks>
    public FittingBuilder Report(Action<ReportBuilder> report)
    {
        ArgumentNullException.ThrowIfNull(report);

        var builder = new ReportBuilder();
        report(builder);

        return Add(new ReportStep(builder.Metrics, builder.Parts, builder.Shown));
    }

    /// <summary>Moves each answer a model gives by the errors it made on the earlier rows of the same key that it did not learn from.</summary>
    /// <param name="key">The column whose value says which rows' errors are read together.</param>
    /// <param name="shrink">How many rows' worth of weight no correction has beside a key's earlier errors, nought or more.</param>
    /// <param name="distance">How far before a row, in the first order column, an earlier row has to lie to be read, in days where it holds moments.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">A column has no name, the order names none, or names one twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The weight or the distance is below nothing or not a number.</exception>
    /// <exception cref="DeclarationException">No output stands above it, or a correction already does.</exception>
    /// <remarks>It fits nothing: <see cref="CorrectStep"/> says how a row reads the earlier errors of its key, and which rows those are.</remarks>
    public FittingBuilder Correct(string key, double shrink, double distance, params string[] orderBy) =>
        Add(new CorrectStep(key, orderBy, shrink) { Distance = distance });

    /// <summary>
    /// Takes saved decisions over into the chain as it stands: their schema, the columns they drop and their output — and
    /// says what that changes.
    /// </summary>
    /// <param name="preset">The saved decisions.</param>
    /// <param name="taken">
    /// What taking them over changes, before anything runs: every column whose decision changes, the output and the
    /// schema's order when they change, and the source's columns the decisions never showed, when the source's first
    /// line can be read now.
    /// </param>
    /// <returns>This builder, going on from the steps the take-over made.</returns>
    /// <exception cref="DeclarationException">The steps the decisions would make break a rule; every fault is said.</exception>
    /// <remarks>
    /// The same take-over as a notebook's and the file door's, <see cref="PipelinePreset.TakeOver"/>: the schema whole,
    /// each drop below the steps that read and make its column, and the output placed whole — a return directly after
    /// the split. A chain that took the schema over at its source lists it here only when it changed since.
    /// </remarks>
    public FittingBuilder Output(PipelinePreset preset, out PresetTakeOver taken)
    {
        ArgumentNullException.ThrowIfNull(preset);

        taken = preset.TakeOver(Declaration, PipelineBuilder.HeaderOf(_chain.Steps, _chain.Rows));
        _chain.TakeOver(taken.Steps, taken.Faults);

        return this;
    }
}
