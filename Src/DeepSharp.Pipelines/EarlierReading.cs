// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

/// <summary>What a history reads of the earlier rows it reads, a column each.</summary>
public enum HistorySummary
{
    /// <summary>Their mean, pulled towards the mean of every training row by the step's weight.</summary>
    Mean,

    /// <summary>Their median.</summary>
    Median,

    /// <summary>The spread between their quartiles: the value three quarters lie below, less the one a quarter lie below.</summary>
    Iqr,

    /// <summary>The values the step's shares of them lie below, a column a share.</summary>
    Quantiles,

    /// <summary>How many earlier rows were read.</summary>
    Count,
}

/// <summary>A second column an earlier row has to lie near a row in to be read, and how much it counts by how far it lies.</summary>
/// <param name="Column">The column: a moment, a whole number or a number; a moment's distance is in days.</param>
/// <param name="Width">How far apart a row and an earlier row it reads may lie, nought or more; nought reads the same value alone.</param>
/// <remarks>
/// The earlier rows of the same farm at the same age, give or take a day, are <c>new HistoryNear("Age", 1)</c>. A curve weighs
/// them by how far they lie: its points are the weights at evenly spaced distances from nothing to the width, read off in a
/// straight line between two, so <c>[1, 0.5]</c> counts a row of the same age one and one a day apart a half. A row of weight
/// nothing is not read. Without a curve every row within the width counts one.
/// </remarks>
public sealed record HistoryNear(string Column, double Width)
{
    /// <summary>The weights at evenly spaced distances from nothing to the width, two at least; none for one each.</summary>
    public IReadOnlyList<double> Curve { get; init; } = [];
}

/// <summary>A value held as a histogram: one column a bin, and the centre of each bin.</summary>
/// <param name="Columns">The columns, one a bin, the history's value first.</param>
/// <param name="Centres">The centre of each bin, in the order of the columns, each larger than the one before.</param>
/// <remarks>
/// A row's histogram is the shares its columns hold, taken as parts of its whole, so a row counts one whatever its columns add
/// up to; a row with a gap, a share below nothing or nothing at all in its columns is not read. Its mean is the centres weighed
/// by its shares, and the mean a history reads is the mean of the earlier rows' means. Its median, its spread and its quantiles
/// are those of the earlier rows' histograms laid on one another, read off between the centres.
/// </remarks>
public sealed record HistoryBins(IReadOnlyList<string> Columns, IReadOnlyList<double> Centres);

/// <summary>How a history reads the earlier rows it reads, as the step says it.</summary>
/// <param name="Shrink">How many rows' worth of weight the training rows' mean has beside a mean.</param>
/// <param name="Window">How many of the last places of the order are read; nought for every one.</param>
/// <param name="Summaries">What is read, a column each.</param>
/// <param name="Shares">The shares the quantiles are read at.</param>
internal readonly record struct HowRead(double Shrink, int Window, IReadOnlyList<HistorySummary> Summaries, IReadOnlyList<double> Shares)
{
    /// <summary>The fewest rows a summary is read from.</summary>
    public int Least { get; init; }

    /// <summary>The near column's width and curve; nothing for every earlier row.</summary>
    public HistoryNear? Near { get; init; }

    /// <summary>The centres of the histogram's bins; nothing for a value of one column.</summary>
    public IReadOnlyList<double>? Centres { get; init; }

    /// <summary>The mean of every training row, which a mean is pulled towards.</summary>
    public double Prior { get; init; }
}

/// <summary>One row a history is read for: where its answers go, its place in the order, and where it lies in the near column.</summary>
/// <param name="Row">The row.</param>
/// <param name="Place">Its place in the declared order.</param>
/// <param name="Near">Where it lies in the near column; not a number where it has no value there.</param>
internal readonly record struct EarlierAsked(int Row, double[] Place, double Near);

/// <summary>
/// What a history reads of the earlier rows of a key it may read: the mean, pulled towards the training rows' mean, or the
/// summaries a step names, each written as a column of its own.
/// </summary>
/// <remarks>
/// A row reads the rows of its key before it, those on the window's last places where a window is said, and of those the ones
/// that lie near it in the near column, each weighed by the curve. Its mean is the weighed mean; its median, its spread and its
/// quantiles are read off the rows in the order of their values, kept once a key, so one row costs a walk over the rows of its
/// key and no sort.
/// </remarks>
internal sealed class EarlierReading(HowRead how)
{
    private static readonly double[] Middle = [0.5];
    private static readonly double[] Quartiles = [0.25, 0.75];

    private readonly List<double> _sorted = [];
    private readonly List<double> _weights = [];
    private double[] _weighed = [];

    /// <summary>Whether the step reads the mean alone, over every earlier row, of a value of one column, as every history did before it could read more.</summary>
    public bool IsTheShrunkMean => how is { Summaries: [HistorySummary.Mean], Near: null, Centres: null, Least: 0 };

    /// <summary>The names of the columns the summaries are written in.</summary>
    /// <param name="into">The name of the column a mean alone is written in.</param>
    /// <returns>That name for the mean alone; otherwise one name a summary, a quantile's by its share in hundredths.</returns>
    public IReadOnlyList<string> Named(string into) =>
        IsTheShrunkMean || how.Summaries is [HistorySummary.Mean]
            ? [into]
            : [.. how.Summaries.SelectMany(summary => summary is HistorySummary.Quantiles
                ? how.Shares.Select(share => string.Create(CultureInfo.InvariantCulture, $"{into}.q{share * 100:0.###}"))
                : [$"{into}.{summary.Word()}"])];

    /// <summary>Writes what one row reads of the earlier rows of its key into its place in each column made.</summary>
    /// <param name="rows">The rows of its key it may read; nothing where there are none.</param>
    /// <param name="asked">The row.</param>
    /// <param name="made">The columns made, one a name <see cref="Named"/> gives, in that order.</param>
    public void Read(Earlier? rows, EarlierAsked asked, double?[][] made)
    {
        if (IsTheShrunkMean)
        {
            made[0][asked.Row] = (rows?.Before(asked.Place, how.Window) ?? default).Blended(how.Shrink, how.Prior);

            return;
        }

        var span = rows?.Span(asked.Place, how.Window) ?? default;
        var count = rows is null ? 0 : Weigh(rows, span, asked.Near);
        var column = 0;

        if (rows is not null && count > 0 && count >= how.Least && how.Summaries.Any(summary => summary is not (HistorySummary.Mean or HistorySummary.Count)))
        {
            Ordered(rows, span);
        }

        foreach (var summary in how.Summaries)
        {
            IReadOnlyList<double> shares = summary switch
            {
                HistorySummary.Median => Middle,
                HistorySummary.Iqr => Quartiles,
                HistorySummary.Quantiles => how.Shares,
                _ => [],
            };

            if (summary is HistorySummary.Count)
            {
                made[column++][asked.Row] = count;
            }
            else if (count < how.Least || (count == 0 && summary is not HistorySummary.Mean))
            {
                column += summary is HistorySummary.Quantiles ? shares.Count : 1;
            }
            else if (summary is HistorySummary.Mean)
            {
                made[column++][asked.Row] = Weighed(rows, span).Blended(how.Shrink, how.Prior);
            }
            else if (summary is HistorySummary.Iqr)
            {
                made[column++][asked.Row] = TrainingValues.Quantile(_sorted, _weights, shares[1]) - TrainingValues.Quantile(_sorted, _weights, shares[0]);
            }
            else
            {
                foreach (var share in shares)
                {
                    made[column++][asked.Row] = TrainingValues.Quantile(_sorted, _weights, share);
                }
            }
        }
    }

    // Weighs every row of the span by how near it lies, nothing for one not read; how many were read.
    private int Weigh(Earlier rows, Range span, double near)
    {
        if (_weighed.Length < rows.Count)
        {
            _weighed = new double[rows.Count];
        }

        var count = 0;

        for (var at = span.Start.Value; at < span.End.Value; at++)
        {
            _weighed[at] = how.Near is { } said ? Weight(said, Math.Abs(rows.Near[at] - near)) : 1;
            count += _weighed[at] > 0 ? 1 : 0;
        }

        return count;
    }

    // The weight of a row as far as this from the row read: none beyond the width, and otherwise the curve read off in a
    // straight line between its two nearest points, or one without a curve.
    private static double Weight(HistoryNear near, double distance)
    {
        if (!(distance <= near.Width))
        {
            return 0;
        }

        if (near.Curve.Count == 0)
        {
            return 1;
        }

        var place = distance / near.Width * (near.Curve.Count - 1);
        var below = Math.Min((int)place, near.Curve.Count - 2);

        return near.Curve[below] + ((near.Curve[below + 1] - near.Curve[below]) * (place - below));
    }

    // The weighed sum and the weight of the rows read.
    private Counted Weighed(Earlier? rows, Range span)
    {
        var sum = 0d;
        var weight = 0d;

        for (var at = span.Start.Value; at < span.End.Value; at++)
        {
            if (_weighed[at] > 0)
            {
                sum += _weighed[at] * rows!.Values[at];
                weight += _weighed[at];
            }
        }

        return new Counted(sum, weight);
    }

    // The values read, smallest first, each with its weight: the rows' own, or the bins of their histograms laid on one another,
    // each bin at its centre with the weighed shares the rows hold in it.
    private void Ordered(Earlier rows, Range span)
    {
        _sorted.Clear();
        _weights.Clear();

        if (how.Centres is { } centres)
        {
            for (var bin = 0; bin < centres.Count; bin++)
            {
                var mass = 0d;

                for (var at = span.Start.Value; at < span.End.Value; at++)
                {
                    mass += _weighed[at] > 0 ? _weighed[at] * rows.Masses[at]![bin] : 0;
                }

                if (mass > 0)
                {
                    _sorted.Add(centres[bin]);
                    _weights.Add(mass);
                }
            }

            return;
        }

        foreach (var at in rows.ByValue)
        {
            if (at >= span.Start.Value && at < span.End.Value && _weighed[at] > 0)
            {
                _sorted.Add(rows.Values[at]);
                _weights.Add(_weighed[at]);
            }
        }
    }
}
