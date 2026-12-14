// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// A pipeline being written, before it has been told how to split.
/// </summary>
/// <remarks>
/// Everything offered here is arithmetic on a row: where the data comes from, which columns are derived
/// from which. Nothing here learns anything from the data as a whole — the operations that do are not
/// methods on this type, and the one door that takes a step from another package refuses a step that says
/// it learns. They arrive with <see cref="FittingBuilder"/>, which is only reachable by splitting. The one
/// thing here that reads every row, <see cref="ProposedKinds"/>, hands a proposal back and puts nothing in
/// the pipeline.
/// </remarks>
public sealed partial class PipelineBuilder
{
    private readonly StepChain _chain = new(null);
    private HeldBack _held;
    private Form? _features;

    internal PipelineBuilder()
    {
    }

    /// <summary>What has been declared so far.</summary>
    public PipelineDeclaration Declaration => _chain.Declaration;

    /// <summary>Adds a declared step. Every verb, including one from another package, comes through here.</summary>
    /// <param name="step">The step to declare. It must not be one that learns from the data.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="InvalidOperationException">
    /// The step learns from the data, or this builder has already been split and is finished.
    /// </exception>
    public PipelineBuilder Add(IPipelineStep step)
    {
        ArgumentNullException.ThrowIfNull(step);
        ThrowIfSplit();

        // A split that came in here stayed on the half that learns nothing: what learns was then taken by this same door, and
        // the split was never ranked by the declared id nor handed the shares held back. Every split comes in through Split.
        if (step is ISplitStep split)
        {
            throw new InvalidOperationException(
                $"'{split.Verb}' divides the rows, and a split comes in through Split(…), which hands back the half of the chain "
                + "that learns. Add takes every other step.");
        }

        // Refused where it is written, by the same rules the declaration keeps — a step that learns, above a
        // split not written yet, among them — rather than at the moment somebody asks for the declaration and
        // has to work out which line made it wrong.
        _chain.Add(step);

        return this;
    }

    /// <summary>Declares that the rows are handed in rather than opened by the pipeline.</summary>
    /// <param name="rows">The rows, for this run.</param>
    /// <param name="description">What they are, for whoever reads the saved file later.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// The escape hatch that keeps the list of readers short: anything a package can turn into rows and a
    /// declared schema comes in here, and the file records what it was rather than pretending it can open
    /// it again by itself.
    /// </remarks>
    public PipelineBuilder Read(IRowSource rows, string description)
    {
        ArgumentNullException.ThrowIfNull(rows);

        _chain.Rows = rows;

        return Add(new ReadRowsStep(description));
    }

    /// <summary>Declares that the rows come from two comma-separated files, joined on the columns they share.</summary>
    /// <param name="left">Where the file whose rows the joined rows are will be, when the pipeline runs.</param>
    /// <param name="right">Where the file each left row takes its partner from will be.</param>
    /// <param name="on">The columns a left row and its partner share, named alike in both files.</param>
    /// <param name="unmatched">What becomes of a left row whose key the right file does not hold: said, never assumed.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">A path is empty, no column is named, or one is named twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">What becomes of an unmatched row is none of the words.</exception>
    /// <remarks>
    /// Two files that are one source, so the join is in the pipeline's file rather than done by hand before it.
    /// <see cref="ReadJoinStep"/> says how the keys are compared, which rows come out, and why rows served later arrive
    /// already joined.
    /// </remarks>
    public PipelineBuilder ReadJoin(string left, string right, IEnumerable<string> on, Unmatched unmatched) =>
        Add(new ReadJoinStep(left, right, on, unmatched));

    /// <summary>What the source's cells say each of its columns holds, for a person to write the schema from.</summary>
    /// <returns>The proposal, worked out over every row the source holds.</returns>
    /// <exception cref="InvalidOperationException">The pipeline does not say yet where its rows come from.</exception>
    /// <remarks>
    /// A value to read and decide from, and never a step: nothing in the chain takes it in, so the schema is written by a
    /// person, once, and replayed as written — not worked out again from whatever the file holds on the day it runs.
    /// </remarks>
    public KindProposal ProposedKinds() =>
        KindProposal.Of(_chain.Rows ?? (_chain.Steps is [IOpensRows source, ..]
            ? source.Open(SourceFolder.WorkingDirectory)
            : throw new InvalidOperationException("This pipeline never says where its rows come from, so there is nothing to propose.")));

    /// <summary>Declares which columns take part, what they hold, and what becomes of the rest.</summary>
    /// <param name="schema">Names the columns, in the order they should reach a model.</param>
    /// <param name="remainder">What becomes of the columns the schema does not name.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">There are no columns, or one is declared twice.</exception>
    public PipelineBuilder Declare(Action<SchemaBuilder> schema, Remainder remainder = Remainder.Drop)
    {
        ArgumentNullException.ThrowIfNull(schema);

        var builder = new SchemaBuilder();
        schema(builder);

        return Add(new DeclareStep(builder.Columns, remainder));
    }

    /// <summary>Declares the columns saved decisions name, taking their schema whole, and says what that decides.</summary>
    /// <param name="preset">The saved decisions.</param>
    /// <param name="declared">
    /// What taking the schema over decides, before anything runs: every column it names, from not declared to how it
    /// stands; and the source's columns the saved decisions never showed, when the columns the source names can be read now
    /// (a comma-separated file's first line, a Parquet file's schema, a workbook's first row, every key a JSON file's
    /// records use).
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="DeclarationException">The schema cannot stand here: it comes directly after the source.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split and is finished.</exception>
    /// <remarks>
    /// The schema only. The columns the decisions drop and the output they name are taken over by
    /// <see cref="FittingBuilder.Output(PipelinePreset, out PresetTakeOver)"/>, once the steps that read and make those
    /// columns are written.
    /// </remarks>
    public PipelineBuilder Declare(PipelinePreset preset, out PresetTakeOver declared)
    {
        ArgumentNullException.ThrowIfNull(preset);
        ThrowIfSplit();

        declared = preset.TakeOverOfTheSchema(Declaration, HeaderOf(_chain.Steps, _chain.Rows));
        _chain.TakeOver(declared.Steps, declared.Faults);

        return this;
    }

    /// <summary>Finishes the pipeline, so it can be run.</summary>
    /// <returns>The declaration with the means to carry it out.</returns>
    /// <exception cref="InvalidOperationException">A share was held back to predict on and nothing splits the rows.</exception>
    public Pipeline Build()
    {
        // A share held back by a pipeline that never divides anything is a promise nothing keeps: the
        // split is what carries it, so without one the rows would all come out as training.
        _held.ThrowIfNothingSplits();

        return new Pipeline(Declaration, _chain.Rows);
    }

    /// <summary>The source's columns as a chain knows them before anything runs.</summary>
    /// <param name="steps">The chain's steps.</param>
    /// <param name="rows">The rows handed in, when they are.</param>
    /// <returns>
    /// The rows' columns; else the columns of the file the chain reads, from the working directory for a relative path —
    /// a comma-separated file's first line, a Parquet file's, a workbook's or a JSON file's columns as its reader says
    /// them; nothing when the source is no file that says them, or the file cannot be read.
    /// </returns>
    /// <remarks>
    /// Every reader of a file is asked the same question, so a take-over says the same of a Parquet file, a workbook or a
    /// JSON file as of the comma-separated file holding the same columns.
    /// </remarks>
    internal static IReadOnlyList<string>? HeaderOf(IReadOnlyList<IPipelineStep> steps, IRowSource? rows)
    {
        if (rows is not null)
        {
            return rows.ColumnNames;
        }

        if (steps is not [INamesItsColumns file, ..])
        {
            return null;
        }

        try
        {
            return file.ColumnNamesIn(SourceFolder.WorkingDirectory);
        }
        catch (Exception unreadable) when (unreadable is IOException or UnauthorizedAccessException or FormatException)
        {
            return null;
        }
    }

    // Where the features land when the pipeline never said: said once, for the split that hands it on and for every line.
    private Form FeaturesLandIn => _features ?? NormaliseStep.DefaultFeatures;

    // Every line of this half goes through the one fan-out, and the steps it declared are added as any step is.
    private PipelineBuilder Many<TLine>(Action<TLine> line, string parameter)
        where TLine : IDeclaresSteps, new() =>
        line.Declared<TLine>(FeaturesLandIn, parameter).Aggregate(this, (chain, step) => chain.Add(step));
}
