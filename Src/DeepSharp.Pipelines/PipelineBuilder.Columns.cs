// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class PipelineBuilder
{
    /// <summary>Puts the rows in order by one or more columns, smallest first.</summary>
    /// <param name="columns">The columns to order by, the one that decides first first.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// What a moving average, a warm-up drop and a gap filled with the value before it need above them: the
    /// order they read is then the one declared here, whichever order the file or the query handed over.
    /// </remarks>
    public PipelineBuilder OrderBy(params string[] columns) => Add(new OrderByStep(columns));

    /// <summary>Adds a column worked out from two others.</summary>
    /// <param name="name">What the new column is called.</param>
    /// <param name="left">The column on the left.</param>
    /// <param name="arithmetic">What to do with them.</param>
    /// <param name="right">The column on the right.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public PipelineBuilder AddFeature(string name, string left, Arithmetic arithmetic, string right) =>
        Add(new AddFeatureStep(name, left, arithmetic, right));

    /// <summary>Writes a moment in time as a place on a circle, so its ends meet.</summary>
    /// <param name="column">The column holding the moment.</param>
    /// <param name="period">Which cycle to place it on.</param>
    /// <param name="form">How to write the two values down.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public PipelineBuilder Cyclical(string column, Period period, Form form) =>
        Add(new CyclicalStep(column, period, form));

    /// <summary>Writes a moment in time as a place on a circle, so its ends meet.</summary>
    /// <param name="column">The column holding the moment.</param>
    /// <param name="period">Which cycle to place it on.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// Written where this pipeline says its features land — between minus one and one, unless
    /// <see cref="DefaultFeatures"/> says otherwise. A place on a circle is a feature like any other.
    /// </remarks>
    public PipelineBuilder Cyclical(string column, Period period) =>
        Add(new CyclicalStep(column, period, FeaturesLandIn));

    /// <summary>Writes moments in time as places on circles in one line, the cycle named per group of columns.</summary>
    /// <param name="period">
    /// Names the cycles and the columns each holds for:
    /// <c>period =&gt; period.HourOfDay("start", "end").DayOfWeek("start")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split and is finished.</exception>
    /// <remarks>
    /// One step a column and cycle, exactly as writing the verb once for each does, so the file, the notebook's blocks and
    /// every fit are what they were. How the two values of a place are written down is a choice about one column and stays
    /// on <see cref="Cyclical(string, Period, Form)"/>. <see cref="PeriodLine"/> has the cycles.
    /// </remarks>
    public PipelineBuilder Cyclical(Action<PeriodLine> period) => Many(period, nameof(period));

    /// <summary>Writes a number as a place on a circle of a length you give, so its ends meet.</summary>
    /// <param name="column">The column holding the number.</param>
    /// <param name="length">How long one turn is, in the column's own units: 7 for an age in days placed on a week.</param>
    /// <param name="form">How to write the two values down.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// The other question from <see cref="Cyclical(string, Period, Form)"/>, which places a moment in time on the calendar's
    /// cycles. The length is said, never taken from the rows.
    /// </remarks>
    public PipelineBuilder Cycle(string column, double length, Form form) =>
        Add(new CycleStep(column, length, form));

    /// <summary>Writes a number as a place on a circle of a length you give, so its ends meet.</summary>
    /// <param name="column">The column holding the number.</param>
    /// <param name="length">How long one turn is, in the column's own units: 7 for an age in days placed on a week.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// Written where this pipeline says its features land — between minus one and one, unless
    /// <see cref="DefaultFeatures"/> says otherwise. A place on a circle is a feature like any other.
    /// </remarks>
    public PipelineBuilder Cycle(string column, double length) =>
        Add(new CycleStep(column, length, FeaturesLandIn));

    /// <summary>Writes numbers as places on circles in one line, the length of a turn named per group of columns.</summary>
    /// <param name="cycle">
    /// Names the lengths and the columns each holds for:
    /// <c>cycle =&gt; cycle.Every(7).Of("age", "day").Every(30).Of("phase")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split and is finished.</exception>
    /// <remarks>
    /// One step a column, exactly as writing the verb once for each does, so the file, the notebook's blocks and every fit are
    /// what they are. How the two values of a place are written down is a choice about one column and stays on
    /// <see cref="Cycle(string, double, Form)"/>. <see cref="CycleLine"/> has the lengths.
    /// </remarks>
    public PipelineBuilder Cycle(Action<CycleLine> cycle) => Many(cycle, nameof(cycle));

    /// <summary>Pulls a column into another shape, by arithmetic that learns nothing.</summary>
    /// <param name="column">The column to reshape.</param>
    /// <param name="maths">Which shape: a logarithm, a root, a reciprocal.</param>
    /// <param name="into">What to call the result; the same column, unless you say otherwise.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// The variance-stabilising transformations. They belong here, before the split, because the logarithm
    /// of a number does not depend on any other number — and a column of money or of volume usually wants
    /// one, because there the ratio carries the meaning and the difference does not.
    /// </remarks>
    public PipelineBuilder Reshape(string column, Maths maths, string? into = null) =>
        Add(new MathsStep(column, maths, into));

    /// <summary>Pulls several columns into other shapes in one line, the shape named per group of columns.</summary>
    /// <param name="shape">
    /// Names the shapes and the columns each holds for:
    /// <c>shape =&gt; shape.Log1P("fare", "volume").Sqrt("age")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split and is finished.</exception>
    /// <remarks>
    /// One step a column reaches the declaration, exactly as writing the verb once a column does, so the file, the
    /// notebook's blocks and every fit are what they were. A result written under another name is a fact about one
    /// column and stays on <see cref="Reshape(string, Maths, string)"/>. <see cref="MathsLine"/> has the shapes.
    /// </remarks>
    public PipelineBuilder Reshape(Action<MathsLine> shape) => Many(shape, nameof(shape));

    /// <summary>Takes a moment in time apart into the pieces people reason with.</summary>
    /// <param name="column">The column holding the moment.</param>
    /// <param name="parts">Which pieces to take out of it.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// The pieces arrive as categories, because a month is not a quantity: March is not three of anything,
    /// and December is not twelve times January. <see cref="FittingBuilder.EncodeCategories"/> then turns them into the
    /// numbers a model can take. Use <see cref="TimePartsAsNumbers(string, TimePart[])"/> where the order is the point.
    /// </remarks>
    public PipelineBuilder TimeParts(string column, params TimePart[] parts) =>
        Add(new TimePartsStep(column, parts));

    /// <summary>Takes moments in time apart in one line, naming the pieces once and the columns they are taken from.</summary>
    /// <param name="parts">
    /// Names the pieces and the columns they come from:
    /// <c>parts =&gt; parts.Taking(TimePart.Month, TimePart.Hour).Of("start", "end")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column, or a group takes no piece.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split and is finished.</exception>
    /// <remarks>
    /// One step a column, as the verb for one column writes it — the pieces arrive as categories here too — so the file,
    /// the notebook's blocks and every fit are what they were. The pieces are a set rather than one kind, so the line
    /// names them once instead of once a kind; <see cref="TimePartLine{TLine}"/> says why.
    /// </remarks>
    public PipelineBuilder TimeParts(Action<CategoryPartLine> parts) => Many(parts, nameof(parts));

    /// <summary>Takes a moment in time apart, as numbers rather than as groups.</summary>
    /// <param name="column">The column holding the moment.</param>
    /// <param name="parts">Which pieces to take out of it.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// For a piece where the order is the point — a year across a long span, where a column per year would
    /// be refused the first time next year arrives.
    /// </remarks>
    public PipelineBuilder TimePartsAsNumbers(string column, params TimePart[] parts) =>
        Add(new TimePartsStep(column, parts, asCategories: false));

    /// <summary>Takes moments in time apart as numbers in one line, naming the pieces once and then their columns.</summary>
    /// <param name="parts">
    /// Names the pieces and the columns they come from:
    /// <c>parts =&gt; parts.Taking(TimePart.Year).Of("start", "end")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column, or a group takes no piece.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split and is finished.</exception>
    /// <remarks>
    /// One step a column, as the verb for one column writes it, so the file, the notebook's blocks and every fit are what
    /// they were. <see cref="TimePartLine{TLine}"/> says why the pieces are named once rather than once a kind.
    /// </remarks>
    public PipelineBuilder TimePartsAsNumbers(Action<NumberPartLine> parts) => Many(parts, nameof(parts));

    /// <summary>Drops the rows at the start that no column can speak for yet.</summary>
    /// <param name="atMost">The most rows this is allowed to drop; beyond it the run stops.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// What you want as soon as there are indicators on the data. A twenty-period average says nothing
    /// about the first nineteen rows, and filling them would invent measurements nobody took: with
    /// indicators, 506 rows are 487 rows of data and nineteen rows of not-yet.
    /// </remarks>
    public PipelineBuilder DropWarmUp(int atMost = 1000) => Add(new DropWarmUpStep(atMost));

    /// <summary>Leaves columns out from here on.</summary>
    /// <param name="columns">The columns to leave out.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// For a column the schema has to name — because a step reads it first, or made it — and nobody wants
    /// handed to a model. A column nobody needs at all is simply left out of the schema.
    /// </remarks>
    public PipelineBuilder Drop(params string[] columns) => Add(new DropColumnsStep(columns));

    /// <summary>Profiles the columns where it stands, on the rows the split trains on.</summary>
    /// <param name="columns">The columns to profile; none, for every column here.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>Evidence, declared before the numbers exist; the run keeps it, the file does not.</remarks>
    public PipelineBuilder Profile(params string[] columns) => Add(new ProfileStep(columns));

    /// <summary>Profiles the columns where it stands, and flags columns of numbers that keep one another's order.</summary>
    /// <param name="rankAbove">
    /// How alike in order two columns may be: two whose Spearman coefficient, on the rows where both hold a number, is above
    /// this in size are flagged. A share above nought, at most one.
    /// </param>
    /// <param name="columns">The columns to profile; none, for every column here.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public PipelineBuilder Profile(double rankAbove, params string[] columns) => Add(new ProfileStep(columns, rankAbove));

    /// <summary>Sets out the rows a correlation between columns is drawn from, on the rows the split trains on.</summary>
    /// <param name="columns">Two or more columns holding numbers.</param>
    /// <param name="shown">Drawn, or as the numbers themselves.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public PipelineBuilder Correlation(IEnumerable<string> columns, Shown shown = Shown.Drawn) =>
        Add(new CorrelationStep(columns, shown));

    /// <summary>Sets out the rows a correlation between columns is drawn from, and which coefficient is shown.</summary>
    /// <param name="columns">Two or more columns holding numbers.</param>
    /// <param name="shown">Drawn, or as the numbers themselves.</param>
    /// <param name="coefficient">Pearson's, how well two columns lie on a line, or Spearman's, how well they keep the same order.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public PipelineBuilder Correlation(IEnumerable<string> columns, Shown shown, Coefficient coefficient) =>
        Add(new CorrelationStep(columns, shown, coefficient));

    /// <summary>Drops every row that has a gap in any of these columns.</summary>
    /// <param name="columns">The columns a row may not have a gap in.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// Here, above the split, where every part loses the row alike. Below it the parts would shrink without
    /// knowing, which is why the split is only offered after this.
    /// </remarks>
    public PipelineBuilder DropGaps(params string[] columns) => Add(new DropGapsStep(columns));

    /// <summary>Settles the gaps in a column, with a value no row decided.</summary>
    /// <param name="column">The column with gaps in it.</param>
    /// <param name="strategy">What goes in them: <see cref="With.Zero"/>, <see cref="With.Constant"/> or <see cref="With.Refuse"/>.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>
    /// Here, where the features are worked out, because nothing about the value came from the rows: a feature worked out
    /// after it is worked out from settled columns rather than inheriting their gaps. What a fill learns from the
    /// training rows is the other half, and it stands below the split.
    /// </remarks>
    public PipelineBuilder SettleGaps(string column, FillStrategy strategy = default) =>
        Add(new SettleGapsStep(column, strategy));

    /// <summary>Settles the gaps of many columns, each the way it is named.</summary>
    /// <param name="gaps">The line: a kind, and the columns it holds for.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentNullException">There is no line.</exception>
    /// <exception cref="ArgumentException">The line names no column, so it declares nothing.</exception>
    /// <remarks>What reaches the declaration is one step a column, exactly as writing the verb once a column does.</remarks>
    public PipelineBuilder SettleGaps(Action<SettleLine> gaps) => Many(gaps, nameof(gaps));

    /// <summary>Scales a column into a range from bounds you give, above the split.</summary>
    /// <param name="column">The column to scale.</param>
    /// <param name="lowest">The lowest value it can hold.</param>
    /// <param name="highest">The highest value it can hold.</param>
    /// <param name="lands">Where the scaled values land; between minus one and one, unless said.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The column has no name, or the range is not one.</exception>
    /// <remarks>
    /// The bounds are knowledge about the column rather than about the rows, so this stands where the features are
    /// worked out and a feature after it is worked out from a column already on the scale a model takes. A scaling that
    /// reads its numbers from the rows is <see cref="FittingBuilder.Normalise(string[])"/>, below the split.
    /// </remarks>
    public PipelineBuilder ScaleGiven(string column, double lowest, double highest, Form lands = Form.Signed) =>
        Add(new ScaleGivenStep(column, new KnownRange(lowest, highest)) { Lands = lands });

    /// <summary>Scales many columns, each between the bounds it is given.</summary>
    /// <param name="scale">The line: a column, and the range it is known to hold.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentNullException">There is no line.</exception>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    public PipelineBuilder ScaleGiven(Action<ScaleGivenLine> scale) => Many(scale, nameof(scale));

    /// <summary>Shuffles the rows before they are divided, in an order drawn from a seed.</summary>
    /// <param name="seed">The number the order is drawn from.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="DeclarationException">The declaration already says the order the rows stand in.</exception>
    /// <remarks>
    /// Without this the rows keep the order they were read in. It is the one thing that decides that order, so it is
    /// never written beside <see cref="OrderBy(string[])"/>; the training loop shuffles again within each epoch, from
    /// its own seed, which is a different question from which rows end up beside which.
    /// </remarks>
    public PipelineBuilder Shuffle(int seed = DeclaredSeeds.Run) =>
        Add(new ShuffleStep(seed).RankedWhereAnIdStands(_chain.Steps));

    /// <summary>Says where the features of this pipeline land, for every scaling that names no kind.</summary>
    /// <param name="range">
    /// Between minus one and one, <see cref="Form.Signed"/>, which is where a network takes its features; or between
    /// nothing and one, <see cref="Form.Unit"/>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The form writes a value as two columns rather than landing one in a range.</exception>
    /// <exception cref="InvalidOperationException">This pipeline already says where its features land, or has been split.</exception>
    /// <remarks>
    /// It holds for every column alike, so it is said once, here, above the split — and a column that names its own
    /// kind keeps it. Nothing of it reaches the file: each scaling is written as the kind that lands its rows there,
    /// so a pipeline that says the range and one that names the kind are the same text.
    /// </remarks>
    public PipelineBuilder DefaultFeatures(Form range)
    {
        ThrowIfSplit();

        // Refused here rather than at the first scaling, because this is where it is written.
        _ = range.Landing();

        if (_features is { } said)
        {
            throw new InvalidOperationException(
                $"This pipeline already lands its features in {said}, and a second range would leave two answers to "
                + "one question. Say it once.");
        }

        // It governs what is written after it, so a step already standing that it would have governed would be left
        // written one way while everything after it is written another.
        if (_chain.Steps.FirstIndexOf<IPlacesOnACircle>() is >= 0 and var governed)
        {
            throw new InvalidOperationException(
                $"Step {governed + 1}, '{_chain.Steps[governed].Verb}', is already written and would have been "
                + $"written in {range} had the range been said first. Say where the features land above the steps it "
                + "governs.");
        }

        _features = range;

        return this;
    }
}
