// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;
using MatPlotLibNet;
using MatPlotLibNet.Indicators;
using Microsoft.Data.Analysis;

namespace DeepSharp.Pipelines;

/// <summary>Which indicator a step asks for.</summary>
/// <remarks>
/// A name rather than a piece of code, because a piece of code cannot be written into a file and read back
/// a year later. Adding one is a case in this list and a row in the adapter's table; the arithmetic itself is
/// borrowed and stays borrowed.
/// </remarks>
public enum Indicator
{
    /// <summary>Simple moving average of a price column.</summary>
    Sma,

    /// <summary>Exponential moving average of a price column.</summary>
    Ema,

    /// <summary>Relative strength index of a price column.</summary>
    Rsi,

    /// <summary>Average true range, from high, low and close.</summary>
    Atr,

    /// <summary>Average directional index, from high, low and close.</summary>
    Adx,

    /// <summary>Commodity channel index, from high, low and close.</summary>
    Cci,

    /// <summary>Williams %R, from high, low and close.</summary>
    WilliamsR,

    /// <summary>On-balance volume, from close and volume.</summary>
    Obv,

    /// <summary>Moving average convergence divergence: three columns.</summary>
    Macd,

    /// <summary>Bollinger bands: three columns.</summary>
    BollingerBands,

    /// <summary>Stochastic oscillator: two columns.</summary>
    Stochastic,

    /// <summary>Volume-weighted average price, from high, low, close and volume.</summary>
    Vwap,
}

/// <summary>
/// Adds an indicator as one or more columns, worked out from the rows that came before.
/// </summary>
/// <remarks>
/// An indicator is a feature with a memory, so it belongs before the split: it learns nothing from the data
/// as a whole, it is arithmetic over a row and its predecessors. Two properties are not negotiable and both
/// are tested rather than promised.
/// <para>
/// <b>The window only looks backwards.</b> A centred average, or anything that reaches forward to smooth,
/// is a leak in mathematical dress — the row would carry what had not happened yet. Every indicator here is
/// held to an impulse test: change one row, and no earlier row may move.
/// </para>
/// <para>
/// <b>The warm-up is a gap, not a fault.</b> An indicator of period N has no value for its first rows and
/// says so with a not-a-number. Here that becomes an absence, because it is one — the value was never
/// computed, rather than computed wrongly. A not-a-number appearing after the first real value is left
/// alone, so the step that refuses those can still see it.
/// </para>
/// </remarks>
public sealed record AddIndicatorStep : IPipelineStep<AddIndicatorStep>, IAddsColumns, IReadsRowOrder, IDescribesColumns
{
    private static readonly NewColumnParameter ColumnKey = new(
        "column", "What the new column is called; an indicator with several parts adds a suffix for each.", "indicator");

    private static readonly OneOfParameter<Indicator> IndicatorKey = new(
        "indicator", "Which indicator, worked out from the rows that came before.", Indicator.Sma);

    private static readonly WholeNumberParameter PeriodKey = new(
        "period", "The look-back in rows, for an indicator that takes one.", 14)
    {
        AtLeast = 1,
    };

    // Each place is a role — high, low, close — so rows with one price may name it in every place.
    private static readonly ColumnsParameter ColumnsKey = new(
        "columns", "The columns it reads, in the order the indicator expects them.", ["close"], ColumnKinds.Numbers)
    {
        Repeatable = true,
    };

    /// <summary>Declares an indicator over the named columns.</summary>
    /// <param name="name">What the new column is called; a many-valued indicator adds a suffix per part.</param>
    /// <param name="indicator">Which indicator.</param>
    /// <param name="columns">The columns it reads, in the order the indicator expects them.</param>
    /// <param name="period">The look-back, for an indicator that takes one.</param>
    /// <exception cref="ArgumentException">A name is empty, or the columns are not what the indicator needs.</exception>
    public AddIndicatorStep(string name, Indicator indicator, IEnumerable<string> columns, int period = 14)
    {
        ArgumentNullException.ThrowIfNull(columns);

        Column = ColumnKey.Require(name)!;
        Kind = IndicatorKey.Require(indicator);
        Period = PeriodKey.Require(period);

        IReadOnlyList<string> given = [.. columns];
        var wanted = Needs(Kind);

        // A rule between two parameters, so it lives with the step that has both.
        if (given.Count != wanted)
        {
            throw new ArgumentException(
                $"{indicator} reads {wanted} column{(wanted == 1 ? string.Empty : "s")} and was given {given.Count}.",
                nameof(columns));
        }

        Columns = ColumnsKey.Require(given);
    }

    /// <inheritdoc />
    public static StepParameters<AddIndicatorStep> Parameters { get; } = new StepParameters<AddIndicatorStep>()
        .With(ColumnKey, step => step.Column)
        .With(IndicatorKey, step => step.Kind)
        .With(PeriodKey, step => step.Period)
        .With(ColumnsKey, step => step.Columns);

    /// <summary>What the new column is called.</summary>
    public string Column { get; }

    /// <summary>Which indicator.</summary>
    public Indicator Kind { get; }

    /// <summary>The columns it reads, in the order the indicator expects them.</summary>
    public IReadOnlyList<string> Columns { get; }

    /// <summary>The look-back, for an indicator that takes one.</summary>
    public int Period { get; }

    /// <inheritdoc />
    public static string Name => "feature.indicator";

    /// <inheritdoc />
    public static string Purpose => "Adds a market indicator worked out from the rows that came before: an average, a strength index, a band.";

    /// <inheritdoc />
    public string Verb => Name;

    /// <inheritdoc />
    public void AddTo(Table table)
    {
        ArgumentNullException.ThrowIfNull(table);

        var frame = new DataFrame(
            Columns.Select(name => (DataFrameColumn)new PrimitiveDataFrameColumn<double>(
                name, table.NumbersOf(name).Select(value => value ?? double.NaN))));

        foreach (var output in Compute(frame))
        {
            table.Put(new Column<double>(output.Column, ColumnKind.Number, WarmUpIsAGap(output.Values, table.RowCount)));
        }
    }

    /// <inheritdoc />
    public ColumnState After(ColumnState before)
    {
        ArgumentNullException.ThrowIfNull(before);

        return Made.Aggregate(before, (state, column) => state.With(column, ColumnKind.Number));
    }

    /// <summary>The columns this indicator makes: its name, or its name and a suffix for each of its parts.</summary>
    public IReadOnlyList<string> Made => [.. Describe(Kind).Parts.Select(Named)];

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    /// <exception cref="FormatException">A parameter is missing, or names an indicator nobody defined.</exception>
    public static AddIndicatorStep ReadFrom(JsonElement element) =>
        new(ColumnKey.Read(element)!, IndicatorKey.Read(element), ColumnsKey.Read(element), PeriodKey.Read(element));

    /// <summary>How many columns an indicator reads.</summary>
    /// <param name="indicator">The indicator.</param>
    /// <returns>The number of columns it expects.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The value is none of the indicators there are: a number cast to the set.</exception>
    public static int Needs(Indicator indicator) => Describe(indicator).Needs;

    // What an indicator is, in one row: the columns it reads, the parts it makes by the suffix each is written under (one part,
    // unnamed, for most of them) and how its own class is built from the frame. The act and the description both read this, so
    // the columns an indicator makes are said in one place, and an indicator nobody wrote a row for is refused, not read as another.
    private sealed record Descriptor(int Needs, IReadOnlyList<string> Parts, Func<AddIndicatorStep, DataFrame, IEnumerable<double[]>> Build);

    private static readonly IReadOnlyList<string> Unnamed = [string.Empty];

    private static readonly Dictionary<Indicator, Descriptor> Descriptors = new()
    {
        [Indicator.Sma] = new(1, Unnamed, (step, frame) => [new Sma(frame.Values(step.Columns[0]), step.Period).Compute()]),
        [Indicator.Ema] = new(1, Unnamed, (step, frame) => [new Ema(frame.Values(step.Columns[0]), step.Period).Compute()]),
        [Indicator.Rsi] = new(1, Unnamed, (step, frame) => [new Rsi(frame.Values(step.Columns[0]), step.Period).Compute()]),
        [Indicator.Atr] = new(3, Unnamed, (step, frame) => [new Atr(step.Hlc(frame), step.Period).Compute()]),
        [Indicator.Adx] = new(3, Unnamed, (step, frame) => [new Adx(step.Hlc(frame), step.Period).Compute()]),
        [Indicator.Cci] = new(3, Unnamed, (step, frame) => [new Cci(step.Hlc(frame), step.Period).Compute()]),
        [Indicator.WilliamsR] = new(3, Unnamed, (step, frame) => [new WilliamsR(step.Hlc(frame), step.Period).Compute()]),
        [Indicator.Obv] = new(2, Unnamed, (step, frame) => [new Obv(frame.Values(step.Columns[0]), frame.Values(step.Columns[1])).Compute()]),
        [Indicator.Macd] = new(1, ["line", "signal", "histogram"], (step, frame) => Macd(new Macd(frame.Values(step.Columns[0])).Compute())),
        [Indicator.BollingerBands] = new(1, ["upper", "middle", "lower"], (step, frame) => Bands(new BollingerBands(frame.Values(step.Columns[0]), step.Period).Compute())),
        [Indicator.Stochastic] = new(3, ["k", "d"], (step, frame) => Stochastic(new Stochastic(step.Hlc(frame), step.Period).Compute())),
        [Indicator.Vwap] = new(4, Unnamed, (step, frame) => [new Vwap(frame.Hlcv(step.Columns[0], step.Columns[1], step.Columns[2], step.Columns[3])).Compute()]),
    };

    private static Descriptor Describe(Indicator indicator) =>
        Descriptors.TryGetValue(indicator, out var found)
            ? found
            : throw new ArgumentOutOfRangeException(nameof(indicator), indicator, "No indicator is described under this value.");

    private string Named(string part) => part.Length == 0 ? Column : $"{Column}_{part}";

    // The frame hands over the column, or the bars, an indicator reads; the indicator is made from its own class.
    private IEnumerable<IndicatorOutput> Compute(DataFrame frame) =>
        Describe(Kind).Build(this, frame).Zip(Made, (series, column) => new IndicatorOutput(column, series));

    // The high, low and close an indicator over candles reads, in the order the step names them.
    private OhlcvBars Hlc(DataFrame frame) => frame.Hlc(Columns[0], Columns[1], Columns[2]);

    private static IEnumerable<double[]> Macd(MacdResult macd) => [macd.MacdLine, macd.SignalLine, macd.Histogram];

    private static IEnumerable<double[]> Bands(BandsResult bands) => [bands.Upper, bands.Middle, bands.Lower];

    private static IEnumerable<double[]> Stochastic(StochasticResult stochastic) => [stochastic.K, stochastic.D];

    private static IEnumerable<double?> WarmUpIsAGap(double[] values, int rows)
    {
        // An indicator says its warm-up in one of two ways, and which one is not something the caller can
        // see: some pad the front with a not-a-number and keep the length, others hand back a shorter array
        // and leave the alignment to whoever asked. Measured on a twenty-period average over 506 rows: 487
        // values came back. Laying a short result against row nought would shift every value backwards by
        // the length of the warm-up, which changes nothing visible and corrupts everything afterwards.
        if (values.Length > rows)
        {
            throw new InvalidOperationException(
                $"The indicator returned {values.Length} values for {rows} rows, which is more than there are.");
        }

        for (var missing = rows - values.Length; missing > 0; missing--)
        {
            yield return null;
        }

        var started = false;

        foreach (var value in values)
        {
            if (!started && double.IsNaN(value))
            {
                // No value yet rather than a value that went wrong: the two are different answers and the
                // library keeps them apart everywhere else, so it keeps them apart here.
                yield return null;

                continue;
            }

            started = true;

            yield return value;
        }
    }
}

/// <summary>
/// One column an indicator makes, and its values as the arithmetic handed them back.
/// </summary>
/// <param name="Column">The column's name.</param>
/// <param name="Values">The values, perhaps fewer than there are rows.</param>
internal readonly record struct IndicatorOutput(string Column, double[] Values);

/// <summary>
/// Adding an indicator to a pipeline.
/// </summary>
public static class IndicatorExtensions
{
    extension(PipelineBuilder pipeline)
    {
        /// <summary>Adds an indicator worked out from the rows that came before.</summary>
        /// <param name="name">What the new column is called.</param>
        /// <param name="indicator">Which indicator.</param>
        /// <param name="columns">The columns it reads, in the order the indicator expects them.</param>
        /// <param name="period">The look-back, for an indicator that takes one.</param>
        /// <returns>The pipeline, so the next verb can be written after it.</returns>
        /// <remarks>The step itself says all of it: <c>.Add(new AddIndicatorStep(name, indicator, columns, period))</c>.</remarks>
        [Obsolete("Use .Add(new AddIndicatorStep(name, indicator, columns, period)).")]
        public PipelineBuilder AddIndicator(string name, Indicator indicator, string[] columns, int period = 14)
        {
            ArgumentNullException.ThrowIfNull(pipeline);

            return pipeline.Add(new AddIndicatorStep(name, indicator, columns, period));
        }
    }

    extension(StepCatalog catalog)
    {
        /// <summary>Teaches a catalog to read the indicator verb back out of a file.</summary>
        /// <returns>The same catalog, so registration reads as one sentence.</returns>
        public StepCatalog WithIndicators()
        {
            ArgumentNullException.ThrowIfNull(catalog);

            catalog.Register<AddIndicatorStep>();

            return catalog;
        }
    }
}

/// <summary>
/// The indicator verb, offered to whichever catalog an application builds.
/// </summary>
public sealed class IndicatorSteps : StepContribution<AddIndicatorStep>;
