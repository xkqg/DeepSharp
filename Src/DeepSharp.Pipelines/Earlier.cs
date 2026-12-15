// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

// One row of a key, wherever it is held: its place in the declared order, and the value a history reads — a histogram's mean,
// with the shares of its whole each bin holds as its mass.
internal readonly record struct Held(double[] Place, double Value)
{
    // Where the row lies in the near column; not a number where it has no value there.
    public double Near { get; init; }

    // The shares of its whole each bin of a histogram holds; nothing for a value of one column.
    public double[]? Mass { get; init; }
}

// The sum and the weight of the rows strictly before a place: all of them, or those on the last places of a window.
internal readonly record struct Counted(double Sum, double Count);

/// <summary>
/// The rows of one key, in their declared order, with the running sum of their values: what came before a place is a
/// search. Where a window reads only the last places, the rows are put in an order that is the same whatever order
/// they were handed in — by place and then by value — and what a window holds is added up row by row, since the
/// difference of two running totals is not the sum of the rows between them once a total has lost the small values a
/// large one swallowed.
/// </summary>
/// <remarks>
/// Shared by <see cref="HistoryStep"/>, whose rows are the training rows alone, and <see cref="KnownHistoryStep"/>,
/// whose rows are the training rows and every other row already known when a later row of the same key arrives — one
/// set of arithmetic for what "the earlier rows of a key" means, once either has assembled which rows those are.
/// </remarks>
internal sealed class Earlier
{
    private readonly double[][] _places;
    private readonly double[] _values;
    private readonly double[] _sums;
    private readonly int[] _starts;
    private int[]? _byValue;

    /// <summary>The rows of one key, ready to be searched.</summary>
    /// <param name="rows">Every row of the key, in no particular order.</param>
    /// <param name="windowed">Whether a window will ever ask for fewer than every row before a place.</param>
    public Earlier(Held[] rows, bool windowed)
    {
        ArgumentNullException.ThrowIfNull(rows);

        Array.Sort(rows, windowed ? (one, other) => Compared(one.Place, other.Place) is var order and not 0 ? order : one.Value.CompareTo(other.Value) : (one, other) => Compared(one.Place, other.Place));

        _places = [.. rows.Select(row => row.Place)];
        _values = [.. rows.Select(row => row.Value)];
        Near = [.. rows.Select(row => row.Near)];
        Masses = [.. rows.Select(row => row.Mass)];
        _sums = new double[rows.Length + 1];

        for (var at = 0; at < rows.Length; at++)
        {
            _sums[at + 1] = _sums[at] + rows[at].Value;
        }

        _starts = [.. Enumerable.Range(0, rows.Length).Where(at => at == 0 || Compared(_places[at - 1], _places[at]) != 0)];
    }

    /// <summary>The sum and the count of the rows strictly before a place: all of them, or those on the last places of a window.</summary>
    /// <param name="place">The place a row stands at.</param>
    /// <param name="window">How many of the last places before it are read; nought for every one of them.</param>
    public Counted Before(double[] place, int window)
    {
        var span = Span(place, window);

        if (window == 0)
        {
            return new Counted(_sums[span.End.Value], span.End.Value);
        }

        var sum = 0d;

        for (var at = span.Start.Value; at < span.End.Value; at++)
        {
            sum += _values[at];
        }

        return new Counted(sum, span.End.Value - span.Start.Value);
    }

    /// <summary>How many rows the key holds.</summary>
    public int Count => _values.Length;

    /// <summary>Each row's value, in the order the rows are held in.</summary>
    public IReadOnlyList<double> Values => _values;

    /// <summary>Where each row lies in the near column.</summary>
    public IReadOnlyList<double> Near { get; }

    /// <summary>The shares each row's histogram holds in its bins; nothing for a value of one column.</summary>
    public IReadOnlyList<double[]?> Masses { get; }

    /// <summary>Where each row is held, smallest value first: worked out the first time it is asked for.</summary>
    public IReadOnlyList<int> ByValue => _byValue ??= [.. Enumerable.Range(0, _values.Length).OrderBy(at => _values[at])];

    /// <summary>Where the rows strictly before a place are held: all of them, or those on the last places of a window.</summary>
    /// <param name="place">The place a row stands at.</param>
    /// <param name="window">How many of the last places before it are read; nought for every one of them.</param>
    public Range Span(double[] place, int window)
    {
        ArgumentNullException.ThrowIfNull(place);

        int low = 0, high = _places.Length;

        while (low < high)
        {
            var middle = (low + high) / 2;

            if (Compared(_places[middle], place) < 0)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        var places = window == 0 ? 0 : _starts.Count(start => start < low);

        return places == 0 ? new Range(0, low) : new Range(_starts[Math.Max(0, places - window)], low);
    }

    internal static int Compared(double[] one, double[] other)
    {
        for (var at = 0; at < one.Length; at++)
        {
            var compared = one[at].CompareTo(other[at]);

            if (compared != 0)
            {
                return compared;
            }
        }

        return 0;
    }
}

// The columns that say what a history reads and whose rows it reads them from: the value, the key that groups rows into
// one history, the columns that order them, and the near column and the histogram's bins where they are said.
internal readonly record struct EarlierColumns(string Value, string Key, IReadOnlyList<string> OrderBy)
{
    public string? Near { get; init; }

    public HistoryBins? Bins { get; init; }
}

// What HistoryStep and KnownHistoryStep both do at Fit: learn the training rows' prior, and keep their key, value and
// place so a replay can read them back — the training floor every history has, however it is read afterwards.
internal static class EarlierFit
{
    // The m-estimate: the mean of what was counted, pulled towards the prior by a weight above nothing — the prior alone
    // where nothing was counted and there is no weight to pull towards it.
    extension(Counted counted)
    {
        internal double Blended(double shrink, double prior) =>
            (counted.Count + shrink) is 0d ? prior : (counted.Sum + (shrink * prior)) / (counted.Count + shrink);
    }

    extension(Table table)
    {
        internal double[][] PlacesBy(IReadOnlyList<string> orderBy)
        {
            var columns = orderBy.Select(table.PlacesIn).ToArray();

            return [.. Enumerable.Range(0, table.RowCount).Select(row => columns.Select(places => places[row]).ToArray())];
        }

        /// <exception cref="InvalidOperationException">No training row holds a number of the column, or a row has a gap where its order is said.</exception>
        internal FittedStepValues FitTheEarlierTrainingRows(IReadOnlyList<Part> parts, EarlierColumns columns)
        {
            var keys = table[columns.Key];
            var order = table.PlacesBy(columns.OrderBy);
            var held = table.HeldRows(columns, order);
            var kept = Enumerable.Range(0, table.RowCount).Where(row => held[row] is not null && parts.IsTraining(row)).ToArray();
            var prior = columns.Bins is null
                ? table.TrainingValues(columns.Value, parts).Learnable("the mean of every training row").Mean
                : new TrainingValues(columns.Value, [.. kept.Select(row => held[row]!.Value.Value).Order()], 0, 0).Learnable("the mean of every training row").Mean;
            var learned = new FittedStepValues();

            learned.Learned("prior", prior);
            learned.Learned("keys", [.. kept.Select(row => keys.TextAt(row)!)]);
            learned.Learned("values", [.. kept.Select(row => held[row]!.Value.Value)]);

            for (var at = 0; at < columns.OrderBy.Count; at++)
            {
                learned.Learned(string.Create(CultureInfo.InvariantCulture, $"order{at + 1}"), [.. kept.Select(row => order[row][at])]);
            }

            if (columns.Near is not null)
            {
                learned.Learned("near", [.. kept.Select(row => held[row]!.Value.Near)]);
            }

            for (var bin = 0; bin < (columns.Bins?.Columns.Count ?? 0); bin++)
            {
                learned.Learned(Bin(bin), [.. kept.Select(row => held[row]!.Value.Mass![bin])]);
            }

            return learned;
        }

        // Each row as a history reads it — its place, its value or its histogram's mean and shares, and where it lies in the
        // near column — or nothing where it has no key, no finite value, no place in the near column, or a histogram with a
        // gap, a share below nothing, or nothing at all in it.
        internal Held?[] HeldRows(EarlierColumns columns, double[][] order)
        {
            var keys = table[columns.Key];
            var near = columns.Near is { } column ? table.PositionsIn(column) : null;
            var bins = (columns.Bins?.Columns ?? [columns.Value]).Select(table.NumbersOf).ToArray();
            var held = new Held?[table.RowCount];

            for (var row = 0; row < table.RowCount; row++)
            {
                var shares = bins.Select(bin => bin[row] ?? double.NaN).ToArray();
                var whole = shares.Sum();

                var unplaced = keys.IsMissing(row) || !double.IsFinite(whole) || (near is not null && !double.IsFinite(near[row]));
                var noHistogram = columns.Bins is not null && (whole <= 0 || shares.Any(share => share < 0));

                if (unplaced || noHistogram)
                {
                    continue;
                }

                held[row] = columns.Bins is { } histogram
                    ? new Held(order[row], shares.Zip(histogram.Centres, (share, centre) => share / whole * centre).Sum()) { Near = near?[row] ?? 0, Mass = [.. shares.Select(share => share / whole)] }
                    : new Held(order[row], shares[0]) { Near = near?[row] ?? 0 };
            }

            return held;
        }

        // The rows a history may read, grouped by key, among the ones the step lets it read.
        internal Dictionary<string, Held[]> ReadableRowsByKey(EarlierColumns columns, double[][] order, Func<int, bool> include)
        {
            var keys = table[columns.Key];
            var held = table.HeldRows(columns, order);

            return Enumerable.Range(0, table.RowCount).Where(row => held[row] is not null && include(row))
                .GroupBy(row => keys.TextAt(row)!, StringComparer.Ordinal)
                .ToDictionary(group => group.Key, group => group.Select(row => held[row]!.Value).ToArray(), StringComparer.Ordinal);
        }
    }

    private static string Bin(int bin) => string.Create(CultureInfo.InvariantCulture, $"share{bin + 1}");

    extension(FittedStepValues fitted)
    {
        /// <summary>Every training row the fit kept, grouped by key, ready for an <see cref="Earlier"/> of its own.</summary>
        /// <param name="columns">The columns the fit kept the rows of.</param>
        internal Dictionary<string, Held[]> TrainingRowsByKey(EarlierColumns columns)
        {
            var learnedKeys = fitted.List("keys");
            var learnedValues = fitted.Curve("values");
            var learnedOrder = Enumerable.Range(1, columns.OrderBy.Count).Select(at => fitted.Curve(string.Create(CultureInfo.InvariantCulture, $"order{at}"))).ToArray();
            var learnedNear = columns.Near is null ? null : fitted.Curve("near");
            var learnedBins = Enumerable.Range(0, columns.Bins?.Columns.Count ?? 0).Select(bin => fitted.Curve(Bin(bin))).ToArray();

            return Enumerable.Range(0, learnedKeys.Count)
                .GroupBy(row => learnedKeys[row], StringComparer.Ordinal)
                .ToDictionary(
                    group => group.Key,
                    group => group.Select(row => new Held([.. learnedOrder.Select(curve => curve[row])], learnedValues[row])
                    {
                        Near = learnedNear?[row] ?? 0,
                        Mass = learnedBins.Length == 0 ? null : [.. learnedBins.Select(bin => bin[row])],
                    }).ToArray(),
                    StringComparer.Ordinal);
        }
    }
}
