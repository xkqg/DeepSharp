// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// A pipeline being written, after it has been told how to split.
/// </summary>
/// <remarks>
/// This is where everything that learns from the data lives, and each of those things is fitted on the
/// training rows alone. There is no way back to <see cref="PipelineBuilder"/>, and the builder the chain
/// started with is finished the moment it is split, so nothing can be added on the far side of the line.
/// </remarks>
public sealed partial class FittingBuilder
{
    private readonly StepChain _chain;
    private readonly Form _features;

    internal FittingBuilder(StepChain chain, Form features)
    {
        _chain = chain;
        _features = features;
    }

    /// <summary>What has been declared so far.</summary>
    public PipelineDeclaration Declaration => _chain.Declaration;

    /// <summary>Adds a declared step, which may be one that is fitted on the training rows.</summary>
    /// <param name="step">The step to declare.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Add(IPipelineStep step)
    {
        ArgumentNullException.ThrowIfNull(step);
        _chain.Add(step);

        return this;
    }

    /// <summary>Fills the gaps in a column, the named way.</summary>
    /// <param name="column">The column with gaps in it.</param>
    /// <param name="strategy">What to put in them — <see cref="With"/> has the names.</param>
    /// <param name="refuseAbove">
    /// The share of the training rows that may be gaps and still be filled; above it the column is left out and
    /// the column saying where the gaps were speaks for it. Nothing, for no limit.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The column has no name, or the strategy is not one of the names.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The share is not one.</exception>
    public FittingBuilder FillMissing(string column, FillStrategy strategy, double? refuseAbove = null) =>
        Add(FillMissingStep.Of(column, strategy, refuseAbove));

    /// <summary>Fills the gaps of several columns in one line, the value named per group of columns.</summary>
    /// <param name="fill">
    /// Names what goes in the gaps and the columns it goes into:
    /// <c>fill =&gt; fill.Median("age").Mean("trades")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    /// <remarks>
    /// One step a column, as writing the verb once a column does. A column with a share of gaps above which filling is
    /// refused keeps <see cref="FillMissing(string, FillStrategy, double?)"/>: that limit has no default, by decision.
    /// </remarks>
    public FittingBuilder FillMissing(Action<GapLine> fill) => Many(fill, nameof(fill));

    /// <summary>Says what happens to values that are not numbers in several columns, in one line.</summary>
    /// <param name="fill">
    /// Names what happens and the columns it happens in: <c>fill =&gt; fill.Refuse("range").Zero("ratio")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    public FittingBuilder FillNaN(Action<NotANumberLine> fill) => Many(fill, nameof(fill));

    /// <summary>Brings a column onto a comparable scale, by numbers learned from the training rows.</summary>
    /// <param name="column">The column to scale.</param>
    /// <param name="scale">Which kind of scaling.</param>
    /// <param name="outOfRange">What happens to a value outside the range the fit learned.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Normalise(
        string column, Scale scale, OutOfRange outOfRange = OutOfRange.Pass) =>
        Add(new NormaliseStep(column, scale, outOfRange));

    /// <summary>Brings several columns onto a comparable scale, by numbers learned from the training rows.</summary>
    /// <param name="columns">The columns to scale, each on its own.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>Each the way a caller who names no kind means it: landing between minus one and one.</remarks>
    public FittingBuilder Normalise(params string[] columns)
    {
        ArgumentNullException.ThrowIfNull(columns);

        foreach (var column in columns)
        {
            Add(new NormaliseStep(column, _features.Landing()));
        }

        return this;
    }

    /// <summary>Brings columns onto a comparable scale in one line, the kind named per group of columns.</summary>
    /// <param name="scale">
    /// Names the kinds and the columns each holds for:
    /// <c>scale =&gt; scale.MidRange("age", "fare").Robust("volume")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line scales nothing.</exception>
    /// <remarks>
    /// One step a column reaches the declaration, exactly as writing the verb once a column does, so the file, the
    /// notebook's blocks and every fit are what they were. <see cref="ScaleBuilder"/> has the kinds.
    /// </remarks>
    public FittingBuilder Normalise(Action<ScaleBuilder> scale) => Many(scale, nameof(scale));

    /// <summary>Writes a column of words down as numbers, using the categories the training rows held.</summary>
    /// <param name="column">The column of words.</param>
    /// <param name="how">One column per category, or one column of places.</param>
    /// <param name="unseen">What happens to a category the training rows never held.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Encode(string column, As how = As.OneHot, Unseen unseen = Unseen.Reserve) =>
        Add(new EncodeStep(column, how, unseen));

    /// <summary>
    /// Cuts a column of text into the ids an embedding takes: the words the training rows held most often, each a whole number, and every row
    /// the same number of them.
    /// </summary>
    /// <param name="column">The column of text.</param>
    /// <param name="length">How many ids every row is written as: a longer text is cut at it, a shorter one filled up with nought.</param>
    /// <param name="vocabulary">How many ids there are, nought for padding and one for a word never seen among them: three at least.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The length is below one, or the vocabulary below three.</exception>
    public FittingBuilder Tokenize(string column, int length, int vocabulary) =>
        Add(new TokenizeStep(column, length, vocabulary));

    /// <summary>
    /// Writes a column of numbers down as how far each value fills a few bins, their edges the quantiles of the training rows:
    /// Gorishniy, Rubachev and Babenko's piecewise linear encoding.
    /// </summary>
    /// <param name="column">The column of numbers.</param>
    /// <param name="bins">How many bins, at least two; fewer where the training rows' quantiles fall together.</param>
    /// <param name="outOfRange">What happens to a value beyond the edges: let through the end bins, held at them, or refused.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder PiecewiseLinear(string column, int bins, OutOfRange outOfRange = OutOfRange.Pass) =>
        Add(new PiecewiseLinearStep(column, bins, outOfRange));

    /// <summary>Brings each row onto a comparable scale, learning nothing.</summary>
    /// <param name="norm">How the row's size is measured.</param>
    /// <param name="columns">The columns that make up the row.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder NormaliseRow(Norm norm, params string[] columns) =>
        Add(new NormaliseRowStep(columns, norm));

    /// <summary>Holds the extreme values of a column to bounds learned from the training rows.</summary>
    /// <param name="column">The column to hold.</param>
    /// <param name="bounds">How the bounds are worked out: by quantile, by spread, or by the middle half.</param>
    /// <param name="at">How far out they sit: a share for a quantile, a multiple otherwise.</param>
    /// <param name="outlier">What happens to a value outside them.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder ClipOutliers(
        string column, Bounds bounds = Bounds.Iqr, double at = 1.5, Outlier outlier = Outlier.Clip) =>
        Add(new ClipOutliersStep(column, bounds, at, outlier));

    /// <summary>Holds the extreme values of several columns to bounds learned from the training rows, in one line.</summary>
    /// <param name="clip">
    /// Names how the bounds are worked out and the columns each holds for:
    /// <c>clip =&gt; clip.Iqr("fare", "age").Sigma(2.5, "volume")</c>.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The line names no column.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A distance is not one its bounds can use.</exception>
    /// <remarks>
    /// One step a column, as writing the verb once a column does, each holding a value outside its bounds at the bound.
    /// What happens to a value outside them is a fact about one column and stays on
    /// <see cref="ClipOutliers(string, Bounds, double, Outlier)"/>. <see cref="BoundsLine"/> has the ways of finding them.
    /// </remarks>
    public FittingBuilder ClipOutliers(Action<BoundsLine> clip) => Many(clip, nameof(clip));

    /// <summary>Writes every column that stands for a group down as numbers.</summary>
    /// <param name="how">One column per category, or one column of places.</param>
    /// <param name="unseen">What happens to a category the training rows never held.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="InvalidOperationException">Nothing before it declares a category.</exception>
    /// <remarks>
    /// Which columns are categories was said once, where the data was declared or by the step that made the
    /// column. This is one step that takes every category where it stands, so marking one more column a
    /// category does not mean remembering to add a line down here as well.
    /// </remarks>
    public FittingBuilder EncodeCategories(As how = As.OneHot, Unseen unseen = Unseen.Reserve) =>
        Add(new EncodeCategoriesStep(how, unseen));

    /// <summary>Leaves columns out from here on.</summary>
    /// <param name="columns">The columns to leave out.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>The column that says where a gap was is written always, and this is how it is left out.</remarks>
    public FittingBuilder Drop(params string[] columns) => Add(new DropColumnsStep(columns));

    /// <summary>
    /// Sets out how alike the parts a split made are, column by column — the Kolmogorov–Smirnov distance for numbers, the total
    /// variation for words — and flags every distance above a bound.
    /// </summary>
    /// <param name="warnAbove">The distance above which two parts are flagged as unlike: above nought, at most one.</param>
    /// <param name="columns">The columns to compare; none, for every column where it stands but the answer.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Likeness(double warnAbove, params string[] columns) => Add(new LikenessStep(warnAbove, columns));

    /// <summary>
    /// Keeps the training rows of these columns, as counts, so the rows a served model meets can be measured against them —
    /// every column but the id, the answer and the order when none is named. Rows served later are measured by
    /// <see cref="Watching.Watched(PreparedData, IRowSource)"/>, window by window.
    /// </summary>
    /// <param name="warnAbove">The distance above which a window of served rows is flagged: above nought, at most one.</param>
    /// <param name="columns">The columns to keep; none, for every column but the id, the answer and the order.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The bound is not above nought and at most one.</exception>
    public FittingBuilder Watch(double warnAbove, params string[] columns) => Add(new WatchStep(warnAbove, columns));

    /// <summary>Profiles the columns where it stands, on the training rows.</summary>
    /// <param name="columns">The columns to profile; none, for every column here.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Profile(params string[] columns) => Add(new ProfileStep(columns));

    /// <summary>Profiles the columns where it stands, and flags columns of numbers that keep one another's order.</summary>
    /// <param name="rankAbove">
    /// How alike in order two columns may be: two whose Spearman coefficient, on the rows where both hold a number, is above
    /// this in size are flagged. A share above nought, at most one.
    /// </param>
    /// <param name="columns">The columns to profile; none, for every column here.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Profile(double rankAbove, params string[] columns) => Add(new ProfileStep(columns, rankAbove));

    /// <summary>Sets out the rows a correlation between columns is drawn from, on the training rows.</summary>
    /// <param name="columns">Two or more columns holding numbers.</param>
    /// <param name="shown">Drawn, or as the numbers themselves.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Correlation(IEnumerable<string> columns, Shown shown = Shown.Drawn) =>
        Add(new CorrelationStep(columns, shown));

    /// <summary>Sets out the rows a correlation between columns is drawn from, and which coefficient is shown.</summary>
    /// <param name="columns">Two or more columns holding numbers.</param>
    /// <param name="shown">Drawn, or as the numbers themselves.</param>
    /// <param name="coefficient">Pearson's, how well two columns lie on a line, or Spearman's, how well they keep the same order.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder Correlation(IEnumerable<string> columns, Shown shown, Coefficient coefficient) =>
        Add(new CorrelationStep(columns, shown, coefficient));

    /// <summary>Says what happens to a value in a column that is not a number.</summary>
    /// <param name="column">The column to watch.</param>
    /// <param name="strategy">What to do; refusing is the default and usually the right answer.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    public FittingBuilder FillNaN(string column, FillStrategy strategy = default) =>
        Add(new FillNaNStep(column, strategy));

    /// <summary>Names the column a model is being asked to predict.</summary>
    /// <param name="column">The column holding the answer.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>The answer is handed over separately, never among the numbers a model is shown.</remarks>
    public FittingBuilder Target(string column) => Add(new TargetStep(column));

    /// <summary>Names the columns a model is asked to predict as one answer: how a whole is divided among them.</summary>
    /// <param name="columns">The columns, in their order: at least two.</param>
    /// <param name="scaleBy">
    /// The column saying how many the shares are shares of, so predictions come back as how many fell in each; nothing
    /// to have them come back as shares.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">There are fewer than two columns, one has no name, or one is named twice.</exception>
    /// <remarks>Every row's shares sum to one: divide each row by its sum above this, with <see cref="NormaliseRow"/> and L1.</remarks>
    public FittingBuilder Distribution(IEnumerable<string> columns, string? scaleBy = null) =>
        Add(new DistributionStep(columns, scaleBy));

    /// <summary>
    /// Names the columns a model is asked to predict as one answer — how a whole is divided among them — saying whether they
    /// are in an order, and what is left of the whole.
    /// </summary>
    /// <param name="columns">The columns, in their order: at least two.</param>
    /// <param name="scaleBy">
    /// The column saying how many the shares are shares of, so predictions come back as how many fell in each; nothing
    /// to have them come back as shares.
    /// </param>
    /// <param name="ordered">Whether the columns are in an order that means something, as bands of weight are.</param>
    /// <param name="remainder">
    /// The column made for what is left of the whole once the columns are counted, when fewer arrive than were planned; nothing
    /// when the columns hold the whole. It needs <paramref name="scaleBy"/>, and the columns hold counts where it stands.
    /// </param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">
    /// There are fewer than two columns, one has no name, or one is named twice; or a remainder is named without
    /// <paramref name="scaleBy"/>, or under the name of one of the columns.
    /// </exception>
    public FittingBuilder Distribution(IEnumerable<string> columns, string? scaleBy, bool ordered, string? remainder = null) =>
        Add(new DistributionStep(columns, scaleBy, ordered, remainder));

    /// <summary>Names the columns a model is asked to predict as one answer of labels, each nought or one.</summary>
    /// <param name="columns">The columns, in their order: at least two.</param>
    /// <param name="ones">How many of them hold a one on every row: one when a row is exactly one of its things; nought for any number.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">There are fewer than two columns, one has no name, or one is named twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The number of ones is below nought.</exception>
    public FittingBuilder Labels(IEnumerable<string> columns, int ones = 0) => Add(new LabelsStep(columns, ones));

    /// <summary>Names the columns a model is asked to predict as one answer of free numbers, each any finite number.</summary>
    /// <param name="columns">The columns, in their order: at least two.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">There are fewer than two columns, one has no name, or one is named twice.</exception>
    /// <remarks>The numbers come back in their own units, through whatever the steps above did to each.</remarks>
    public FittingBuilder Numbers(IEnumerable<string> columns) => Add(new NumbersStep(columns));

    /// <summary>Names an answer read from a column rows later, in the declared order: the value then, or the return by then.</summary>
    /// <param name="column">The column the answer is read from.</param>
    /// <param name="ahead">How many rows later, at least one.</param>
    /// <param name="as">The value itself, or the return on the row's own value.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <exception cref="ArgumentException">The column has no name.</exception>
    /// <exception cref="ArgumentOutOfRangeException">It reads less than one row ahead.</exception>
    /// <exception cref="DeclarationException">
    /// It does not stand below a split in time whose gap is at least as wide, the rows ordered by that split's column
    /// alone; or it is a return on a column a step above it changes.
    /// </exception>
    public FittingBuilder Ahead(string column, int ahead, AheadAs @as = AheadAs.Value) => Add(new AheadStep(column, ahead, @as));

    /// <summary>Finishes the pipeline, so it can be run.</summary>
    /// <returns>The declaration with the means to carry it out.</returns>
    public Pipeline Build() => new(Declaration, _chain.Rows);

    // Every line of this half goes through the one fan-out, and the steps it declared are added as any step is.
    private FittingBuilder Many<TLine>(Action<TLine> line, string parameter)
        where TLine : IDeclaresSteps, new()
    {
        foreach (var step in line.Declared<TLine>(_features, parameter))
        {
            Add(step);
        }

        return this;
    }
}
