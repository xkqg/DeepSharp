// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>What a history reads: how far back, how near, and what of the earlier rows it reads.</summary>
/// <param name="Shrink">How many rows' worth of weight the mean of every training row has: nothing only with a window, or beside another summary.</param>
/// <param name="Window">How many of the last places of the order are read: nought for every earlier row.</param>
/// <remarks>
/// A window counts distinct places of the order, so rows of one date are one place, a window never cuts between them, and it
/// holds more rows than it has places where several stand on one. Without a window there must be a weight, since a key with few
/// rows is pulled towards the mean of every training row or it reads nothing; with one, a weight of nothing is the plain mean of
/// the rows it holds, and a window that holds none reads the mean of every training row. A weight pulls a mean and nothing
/// else, so beside any summary but the mean alone there is none, and a summary of too few rows is a gap where
/// <see cref="Least"/> says so.
/// </remarks>
public readonly record struct HistoryReach(double Shrink, int Window)
{
    /// <summary>The second column an earlier row has to lie near a row in to be read, and how much it counts by how far; nothing for every earlier row.</summary>
    public HistoryNear? Near { get; init; }

    /// <summary>What is read of the earlier rows, a column each; nothing for their mean alone, pulled towards the training rows' mean.</summary>
    public IReadOnlyList<HistorySummary>? Summaries { get; init; }

    /// <summary>The shares the quantiles are read at, each from nought to one: said exactly when the summaries read quantiles.</summary>
    public IReadOnlyList<double>? Shares { get; init; }

    /// <summary>The fewest earlier rows a summary is read from: fewer read a gap, but for their count. Nought for any number.</summary>
    public int Least { get; init; }

    /// <summary>The value's columns and their centres when it is a histogram, one column a bin; nothing for a value of one column.</summary>
    public HistoryBins? Bins { get; init; }
}

/// <summary>
/// What the earlier rows of the same kind held, as one number: the mean of a column over the rows of a row's key that came
/// strictly before it, pulled towards the mean of every training row — the m-estimate a type history or a farm history is.
/// </summary>
/// <typeparam name="TSelf">The step itself.</typeparam>
/// <remarks>
/// <para>
/// A row reads <c>(sum + shrink · prior) / (count + shrink)</c>, where the sum and the count are of the rows of its key that come
/// before it in the order its <see cref="OrderBy"/> columns say — the first deciding, each next one between rows the ones before
/// call equal — and the prior is the mean of the column over every training row. A row of the same order as another is not before
/// it, so no row reads its own value, one written beside it, or a later one, and a key no row holds, or a gap in the key, reads
/// the prior.
/// </para>
/// <para>
/// What every such step learns is the training rows themselves — each one's key, its place in the order and its value — and the
/// prior: the floor every key has, fitted once and replayed unchanged, so a row served alone, long afterwards, still reads its
/// key's training rows. A training row reads the floor and nothing else, so nothing a model is chosen or measured on reaches
/// what it learns from. What one step of this kind differs from another in is only which rows besides the floor a row that is
/// not a training row may read.
/// </para>
/// </remarks>
public abstract record EarlierRowsStep<TSelf>
    where TSelf : EarlierRowsStep<TSelf>
{
    private protected static readonly ColumnParameter KeyKey = new(
        "key", "The column whose value says which rows are of one kind: a farm, a type.", "key", ColumnKinds.Any);

    private protected static readonly ColumnParameter ValueKey = new(
        "value", "The column of numbers whose mean over the earlier rows of the same kind is read.", "value", ColumnKinds.Numbers);

    private protected static readonly ColumnsParameter OrderByKey = new(
        "orderBy", "The columns that say which rows came before a row: the first decides, each next one decides between rows the ones before call equal.",
        ["when"], ColumnKinds.Ordered);

    private protected static readonly NumberParameter ShrinkKey = new(
        "shrink", "How many rows' worth of weight the mean of every training row has beside a key's own rows, above nothing: the larger, the more a key with few rows is pulled towards it.", 3)
    {
        AtLeast = 0,
    };

    private protected static readonly ColumnParameter NearKey = new(
        "near", "A second column an earlier row has to lie near a row in to be read: the age of a flock, say. Left out, every earlier row is read.", ColumnKinds.Ordered);

    private protected static readonly NumberParameter WidthKey = new(
        "width", "How far apart in the near column a row and an earlier row it reads may lie, in days where it holds moments; left out, nothing: the same value alone.", 0)
    {
        AtLeast = 0,
        LeftOut = 0,
    };

    private protected static readonly NumbersParameter CurveKey = new(
        "curve", "How much an earlier row counts by how far it lies in the near column: the weights at evenly spaced distances from nothing to the width, read off between them. Left out, every row within the width counts one.", [])
    {
        Optional = true,
        AtLeast = 0,
    };

    private protected static readonly SeveralOfParameter<HistorySummary> SummariesKey = new(
        "summaries", "What is read of the earlier rows, a column each: their mean, pulled towards the training rows' mean; their median; the spread between their quartiles; their quantiles at the shares; and how many were read. Left out, the mean alone.", [HistorySummary.Mean])
    {
        LeftOut = [HistorySummary.Mean],
    };

    private protected static readonly NumbersParameter SharesKey = new(
        "shares", "The shares the quantiles are read at, each from nought to one: 0.1 and 0.9 for the tenth and the ninetieth percentile.", [])
    {
        Optional = true,
        AtLeast = 0,
        AtMost = 1,
    };

    private protected static readonly WholeNumberParameter LeastKey = new(
        "least", "The fewest earlier rows a summary is read from: fewer read a gap, but for their count. Left out, any number.", 0)
    {
        AtLeast = 0,
        LeftOut = 0,
    };

    private protected static readonly ColumnsParameter ValuesKey = new(
        "values", "The other columns of a value held as a histogram, one a bin, the value's own column being the first: the share of a flock in each weight class. Left out, the value alone.", [], ColumnKinds.Numbers)
    {
        Optional = true,
    };

    private protected static readonly NumbersParameter CentresKey = new(
        "centres", "The centre of each bin of the histogram, smallest first, in the order of its columns.", [])
    {
        Optional = true,
    };

    private protected static readonly WholeNumberParameter WindowKey = new(
        "window", "How many of the last places of the order a row reads, rows of one place counting as one; left out, every earlier row. A window of nothing is read with a weight of nothing too.", 3)
    {
        AtLeast = 1,
        LeftOut = 0,
    };

    /// <summary>Declares the step from what every history is told.</summary>
    /// <param name="key">The column whose value says which rows are of one kind.</param>
    /// <param name="value">The column of numbers whose earlier mean is read.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <param name="reach">How far back the rows read and what the training rows' mean weighs.</param>
    /// <exception cref="ArgumentException">A column has no name, the order names none, or names one twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The weight is below nothing or not a number, the window is below nothing, or there is neither a weight above nothing nor a window.</exception>
    /// <exception cref="ArgumentException">A summary, a share, a column of the histogram or a point of the curve is said where it means nothing, or is missing where it is needed.</exception>
    private protected EarlierRowsStep(string key, string value, IEnumerable<string> orderBy, HistoryReach reach)
    {
        ArgumentNullException.ThrowIfNull(orderBy);

        var summaries = SummariesKey.Require(reach.Summaries ?? SummariesKey.LeftOut!);
        var meanAlone = summaries is [HistorySummary.Mean];

        if (double.IsNaN(reach.Shrink) || reach.Shrink < 0 || reach.Window < 0 || (meanAlone && reach.Shrink is 0d && reach.Window == 0))
        {
            throw new ArgumentOutOfRangeException(
                nameof(reach),
                string.Create(CultureInfo.InvariantCulture, $"a weight of {reach.Shrink} and a window of {reach.Window}"),
                "The weight of the training rows' mean is above nothing, unless a window says how many places are read: then it may be nothing.");
        }

        if (!meanAlone && reach.Shrink > 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(reach),
                string.Create(CultureInfo.InvariantCulture, $"'shrink' {reach.Shrink} beside '{string.Join("', '", summaries.Select(each => each.Word()))}'"),
                "'shrink' pulls a mean towards the training rows' mean and nothing else: beside any summary but the mean alone it is nothing.");
        }

        Key = KeyKey.Require(key);
        Value = ValueKey.Require(value);
        OrderBy = OrderByKey.Require([.. orderBy]);
        Shrink = ShrinkKey.Require(reach.Shrink);
        Window = reach.Window;
        Summaries = summaries;
        Shares = SharesKey.Require(reach.Shares ?? []);
        Least = LeastKey.Require(reach.Least);
        Near = reach.Near is { } near ? Nearness(near) : null;
        Bins = reach.Bins is { } bins ? Binned(bins) : null;

        if (summaries.Contains(HistorySummary.Quantiles) != Shares.Count > 0)
        {
            throw new ArgumentException("'shares' says where the quantiles are read, and is said exactly when the summaries read quantiles.", nameof(reach));
        }
    }

    /// <summary>The column whose value says which rows are of one kind.</summary>
    public string Key { get; }

    /// <summary>The column of numbers whose earlier mean is read.</summary>
    public string Value { get; }

    /// <summary>The columns that say which rows came before a row, the one that decides first first.</summary>
    public IReadOnlyList<string> OrderBy { get; }

    /// <summary>How many rows' worth of weight the training rows' mean has beside a key's own rows.</summary>
    public double Shrink { get; }

    /// <summary>How many of the last places of the order a row reads; nought for every earlier row.</summary>
    public int Window { get; }

    /// <summary>What is read of the earlier rows, a column each: the mean alone unless said.</summary>
    public IReadOnlyList<HistorySummary> Summaries { get; }

    /// <summary>The shares the quantiles are read at; none unless the summaries read quantiles.</summary>
    public IReadOnlyList<double> Shares { get; }

    /// <summary>The fewest earlier rows a summary is read from; nought for any number.</summary>
    public int Least { get; }

    /// <summary>The second column an earlier row has to lie near a row in, and how much it counts by how far; nothing for every earlier row.</summary>
    public HistoryNear? Near { get; }

    /// <summary>The value's columns and their centres when it is read as a histogram; nothing for a value of one column.</summary>
    public HistoryBins? Bins { get; }

    /// <summary>Every column whose earlier rows are read: the value's, or every bin of its histogram, the value's first.</summary>
    public IReadOnlyList<string> Values => Bins?.Columns ?? [Value];

    // The value it reads, the key that groups the rows and the columns that order them.
    private protected EarlierColumns Columns => new(Value, Key, OrderBy) { Near = Near?.Column, Bins = Bins };

    /// <summary>The name of the column it makes, when one was said; nothing, for the name it makes up.</summary>
    public string? Written
    {
        get;
        init => field = IntoKey.Require(value);
    }

    /// <summary>The name of the column it makes: the one said, or the value's name, what the step is called, and the key's name.</summary>
    public string Into => Written ?? $"{Value}_{Called}_{Key}";

    // The key the name of the column a step makes is written under, with the example its description gives.
    private protected abstract NewColumnParameter IntoKey { get; }

    // How the rows are read, as the step says it.
    private HowRead How => new(Shrink, Window, Summaries, Shares) { Least = Least, Near = Near, Centres = Bins?.Centres };

    // What every history is written with, in the order it is written: the keys it shares, then the name of what it makes.
    private protected static StepParameters<TStep> Declared<TStep>(NewColumnParameter into)
        where TStep : EarlierRowsStep<TSelf>, IPipelineStep<TStep> =>
        new StepParameters<TStep>()
            .With(KeyKey, step => step.Key)
            .With(ValueKey, step => step.Value)
            .With(OrderByKey, step => step.OrderBy)
            .With(ShrinkKey, step => step.Shrink)
            .With(WindowKey, step => step.Window)
            .With(into, step => step.Written)
            .With(NearKey, step => step.Near?.Column ?? string.Empty)
            .With(WidthKey, step => step.Near?.Width ?? 0)
            .With(CurveKey, step => step.Near?.Curve ?? [])
            .With(SummariesKey, step => step.Summaries)
            .With(SharesKey, step => step.Shares)
            .With(LeastKey, step => step.Least)
            .With(ValuesKey, step => step.Bins?.Columns.Skip(1).ToArray() ?? [])
            .With(CentresKey, step => step.Bins?.Centres ?? []);

    // A history read back out of a file, made by the step's own constructor from the keys every history shares.
    private protected static TStep Read<TStep>(JsonElement element, NewColumnParameter into, Func<string, string, IReadOnlyList<string>, HistoryReach, TStep> made)
        where TStep : EarlierRowsStep<TSelf>
    {
        var near = NearKey.Read(element);
        var width = WidthKey.Read(element);
        var curve = CurveKey.Read(element);
        var value = ValueKey.Read(element);
        var values = ValuesKey.Read(element);
        var centres = CentresKey.Read(element);

        var reach = new HistoryReach(ShrinkKey.Read(element), WindowKey.Read(element))
        {
            Near = near.Length == 0 && width == 0 && curve.Count == 0 ? null : new HistoryNear(near, width) { Curve = curve },
            Summaries = SummariesKey.Read(element),
            Shares = SharesKey.Read(element),
            Least = LeastKey.Read(element),
            Bins = values.Count == 0 && centres.Count == 0 ? null : new HistoryBins([value, .. values], centres),
        };

        return (TStep)(made(KeyKey.Read(element), value, OrderByKey.Read(element), reach) with { Written = into.Read(element) });
    }

    // The near column, its width and its curve, each held to its key; a curve has two points at least and a width to spread over.
    private static HistoryNear Nearness(HistoryNear near)
    {
        var curve = CurveKey.Require(near.Curve ?? []);

        if (string.IsNullOrWhiteSpace(near.Column))
        {
            throw new ArgumentException("'width' and 'curve' say how near an earlier row lies in the column 'near' names, and no 'near' is said.", nameof(near));
        }

        if (curve.Count == 1 || (curve.Count > 1 && (near.Width is 0d || curve.All(weight => weight is 0d))))
        {
            throw new ArgumentException("'curve' holds two weights at least, not every one nothing, spread over a width above nothing.", nameof(near));
        }

        return new HistoryNear(NearKey.Require(near.Column), WidthKey.Require(near.Width)) { Curve = curve };
    }

    // The histogram's columns, the value's first, and one centre a column, smallest first.
    private HistoryBins Binned(HistoryBins bins)
    {
        var columns = ValuesKey.Require(bins.Columns ?? []);
        var centres = CentresKey.Require(bins.Centres ?? []);

        if (columns.Count < 2 || columns[0] != Value || centres.Count != columns.Count || centres.Zip(centres.Skip(1)).Any(pair => pair.First >= pair.Second))
        {
            throw new ArgumentException(
                $"A histogram names two columns at least, '{Value}', the value, first, and one centre a column, each larger than the one before.", nameof(bins));
        }

        return new HistoryBins(columns, centres);
    }

    // What the step is called in the name of the column it makes when none is said.
    private protected abstract string Called { get; }

    /// <summary>
    /// The names of the columns it makes: <see cref="Into"/> for the mean alone, and otherwise one a summary, <see cref="Into"/>
    /// and the summary's word, a quantile's by its share in hundredths — <c>.q90</c> for 0.9.
    /// </summary>
    public IReadOnlyList<string> Made => new EarlierReading(How).Named(Into);

    /// <summary>The columns a step leaves behind: those it found, and the ones it makes.</summary>
    /// <param name="before">The columns before the step.</param>
    /// <returns>The columns after it.</returns>
    public ColumnState After(ColumnState before)
    {
        ArgumentNullException.ThrowIfNull(before);

        return Made.Aggregate(before, (state, name) => state.With(name, ColumnKind.Number));
    }

    /// <summary>Learns the training rows of every key, each with its place and its value, and the mean of every training row.</summary>
    /// <param name="table">The data.</param>
    /// <param name="parts">Which part each row belongs to.</param>
    /// <returns>What was learned.</returns>
    /// <exception cref="InvalidOperationException">No training row holds a number of the column, or a row has a gap where its order is said.</exception>
    public FittedStepValues Fit(Table table, IReadOnlyList<Part> parts)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(parts);

        var learned = table.FitTheEarlierTrainingRows(parts, Columns);

        Remember(table, parts, learned);

        return learned;
    }

    /// <summary>Writes beside every row what it reads of the rows of its key it may read that came strictly before it.</summary>
    /// <param name="table">The data, changed in place.</param>
    /// <param name="fitted">What the fit learned.</param>
    /// <exception cref="InvalidOperationException">A row has a gap where its order is said.</exception>
    public void ApplyTo(Table table, FittedStepValues fitted)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(fitted);

        var reading = new EarlierReading(How with { Prior = fitted.Number("prior") });
        var floorRows = fitted.TrainingRowsByKey(Columns);
        var keys = table[Key];
        var order = table.PlacesBy(OrderBy);
        var known = Known(table, fitted, floorRows, order);
        var floor = floorRows.ToDictionary(group => group.Key, group => new Earlier(group.Value, Window > 0), StringComparer.Ordinal);
        var every = known.Context.Count == 0
            ? floor
            : floorRows.Keys.Union(known.Context.Keys, StringComparer.Ordinal).ToDictionary(
                key => key,
                key => new Earlier([.. floorRows.GetValueOrDefault(key, []), .. known.Context.GetValueOrDefault(key, [])], Window > 0),
                StringComparer.Ordinal);
        var near = Near is { } said ? table.PositionsIn(said.Column) : null;
        var names = Made;
        var made = names.Select(_ => new double?[table.RowCount]).ToArray();

        for (var row = 0; row < table.RowCount; row++)
        {
            // A training row reads the floor alone; every other row the floor and whatever else it may read.
            var readable = known.IsMember(row) ? floor : every;
            var rows = !keys.IsMissing(row) && readable.TryGetValue(keys.TextAt(row)!, out var held) ? held : null;

            reading.Read(rows, new EarlierAsked(row, order[row], near?[row] ?? 0), made);
        }

        for (var column = 0; column < names.Count; column++)
        {
            table.Put(new Column<double>(names[column], ColumnKind.Number, made[column]));
        }
    }

    // What a step keeps of the fit beyond the floor; nothing, unless it reads more than the floor.
    private protected virtual void Remember(Table table, IReadOnlyList<Part> parts, FittedStepValues learned)
    {
    }

    // Which rows are training rows, reading the floor alone, and which rows besides the floor the others may read, by key.
    private protected abstract KnownRows Known(Table table, FittedStepValues fitted, IReadOnlyDictionary<string, Held[]> floor, double[][] order);
}

/// <summary>Which rows read the floor alone, and what the other rows may read besides it.</summary>
/// <param name="IsMember">Whether a row is one of the training rows, and so reads the floor alone.</param>
/// <param name="Context">The rows a row that is not may read besides the floor, by key.</param>
internal readonly record struct KnownRows(Func<int, bool> IsMember, IReadOnlyDictionary<string, Held[]> Context)
{
    /// <summary>The floor alone, for every row.</summary>
    internal static KnownRows FloorAlone { get; } = new(_ => true, new Dictionary<string, Held[]>(StringComparer.Ordinal));
}

/// <summary>
/// What the earlier training rows of the same kind held, as one number: the mean of a column over the training rows of a row's
/// key that came strictly before it, pulled towards the mean of every training row.
/// </summary>
/// <remarks>
/// Every row reads the training rows alone, so the column it reads may be the answer: a training row reads only training rows
/// before it, and every other row only training rows, so nothing a model is chosen or measured on reaches a feature. It reads
/// no row in the order the rows stand in, so it asks for no order and no particular split above it. The pipeline's file
/// carries those training rows' values. The number is in the units of the column it reads, and lands in no range until a scale
/// says where. <see cref="EarlierRowsStep{TSelf}"/> says how the number is made.
/// </remarks>
public sealed record HistoryStep : EarlierRowsStep<HistoryStep>, IFittedStep, IPipelineStep<HistoryStep>, IDescribesColumns, IReadsEarlierValues
{
    private static readonly NewColumnParameter IntoParameter = new(
        "into", "The name of the column it makes; left out, the value's name, 'history' and the key's name.", "value_history_key", optional: true);

    /// <summary>Declares that each row reads what the earlier training rows of its key held.</summary>
    /// <param name="key">The column whose value says which rows are of one kind.</param>
    /// <param name="value">The column of numbers whose earlier mean is read.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <param name="shrink">How many rows' worth of weight the training rows' mean has, above nothing.</param>
    /// <exception cref="ArgumentException">A column has no name, the order names none, or names one twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The weight is not above nothing.</exception>
    public HistoryStep(string key, string value, IEnumerable<string> orderBy, double shrink)
        : this(key, value, orderBy, new HistoryReach(shrink, 0))
    {
    }

    /// <summary>Declares that each row reads what the last earlier training rows of its key held.</summary>
    /// <param name="key">The column whose value says which rows are of one kind.</param>
    /// <param name="value">The column of numbers whose earlier mean is read.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <param name="reach">How far back the rows read and what the training rows' mean weighs.</param>
    /// <exception cref="ArgumentException">A column has no name, the order names none, or names one twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The weight is below nothing or not a number, the window is below nothing, or there is neither a weight above nothing nor a window.</exception>
    public HistoryStep(string key, string value, IEnumerable<string> orderBy, HistoryReach reach)
        : base(key, value, orderBy, reach)
    {
    }

    /// <inheritdoc />
    public static StepParameters<HistoryStep> Parameters { get; } = Declared<HistoryStep>(IntoParameter);

    /// <inheritdoc />
    public static string Name => "history";

    /// <inheritdoc />
    public static string Purpose => "Writes beside each row the mean of a column over the earlier training rows of its key, pulled towards the training rows' mean.";

    /// <inheritdoc />
    public static int Since => 10;

    /// <inheritdoc />
    public string Verb => Name;

    /// <inheritdoc />
    private protected override NewColumnParameter IntoKey => IntoParameter;

    /// <inheritdoc />
    private protected override string Called => "history";

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    public static HistoryStep ReadFrom(JsonElement element) => Read(element, IntoParameter, (key, value, orderBy, reach) => new HistoryStep(key, value, orderBy, reach));

    /// <inheritdoc />
    private protected override KnownRows Known(Table table, FittedStepValues fitted, IReadOnlyDictionary<string, Held[]> floor, double[][] order) => KnownRows.FloorAlone;
}
