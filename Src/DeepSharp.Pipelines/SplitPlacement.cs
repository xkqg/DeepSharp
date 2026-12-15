// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>The one key a step that ranks rows takes to say it ranks by the declared id instead of the whole record.</summary>
/// <remarks>
/// Shared by every step <see cref="RowGroup.Of"/> serves, so a file says "by the declared id" once, the same
/// way, wherever it is read. Left out, as every file before this key existed is, a step ranks by the whole record exactly
/// as it always has — declaring an id changes nothing on its own, until a step is asked to rank by it.
/// </remarks>
internal static class Ranking
{
    /// <summary>Whether a step ranks by the declared id rather than the whole record; left out, it does not.</summary>
    internal static readonly TrueOrFalseParameter ByIdKey = new(
        "byId", "Whether to rank by the declared id rather than the whole record. Left out, by the whole record.", example: false)
    {
        LeftOut = false,
    };

    extension<TStep>(TStep step)
        where TStep : IPipelineStep
    {
        /// <summary>This step, ranking by the declared id where it is a step that ranks rows and the steps above declare an id.</summary>
        /// <param name="above">The steps written before it.</param>
        /// <returns>The step ranking by the id, or the step as it is.</returns>
        internal TStep RankedWhereAnIdStands(IReadOnlyList<IPipelineStep> above) =>
            above.IdColumn() is not null && step is IRanksRows ranks ? (TStep)ranks.RankedById() : step;
    }
}

/// <summary>A step that ranks the rows by a digest of what each says, and may rank them by the declared id instead.</summary>
/// <remarks>
/// The one thing the builder and the rule about an id need to know of such a step, said by the step itself: there used to
/// be one switch over the step types for setting it and another for reading it, and the first had forgotten the shuffle.
/// </remarks>
internal interface IRanksRows : IPipelineStep
{
    /// <summary>Whether this step ranks by the declared id rather than the whole record.</summary>
    bool ById { get; }

    /// <summary>The column whose rows the step deals together; empty when it deals by none.</summary>
    string Group => string.Empty;

    /// <summary>This step, ranking by the declared id.</summary>
    /// <returns>The same step with <see cref="ById"/> set.</returns>
    IRanksRows RankedById();
}

/// <summary>A row's rank when a declared id is in force: by the id first, by the whole record only to break a tie.</summary>
/// <param name="Primary">The seeded rank of the id.</param>
/// <param name="Tie">The seeded rank of the whole record, which a repeated id leaves to break.</param>
/// <remarks>
/// An id is a group, named by the person who declared it — "a flock number, a customer code" — and never
/// promised to be one row: two rows of one id rank together by it, and only between two different ids does
/// the whole record decide which comes first.
/// </remarks>
internal readonly record struct CompositeRank(RowKey Primary, RowKey Tie) : IComparable<CompositeRank>
{
    /// <inheritdoc />
    public int CompareTo(CompositeRank other)
    {
        var primary = Primary.CompareTo(other.Primary);

        return primary != 0 ? primary : Tie.CompareTo(other.Tie);
    }
}

/// <summary>
/// What deals together, and so how rows rank by a seed: the rows that say the same thing, or the rows of one group — the
/// declared id, a block of time.
/// </summary>
/// <remarks>
/// SHA-256 rather than a generator of random numbers: a generator shuffles places, so the same rows in another order were dealt
/// differently, while a digest of what a row says ranks it the same wherever it stands, on every machine. A group is ranked by
/// the same digest over its value alone, so adding or dropping a feature column never moves a row to another part, and the
/// whole record only breaks a tie between two groups.
/// </remarks>
internal sealed class RowGroup
{
    private readonly Table _table;
    private readonly string _name;
    private readonly Func<int, string>? _of;

    private RowGroup(Table table, string name, Func<int, string>? of)
    {
        _table = table;
        _name = name;
        _of = of;
    }

    /// <summary>
    /// The group a step that ranks rows deals by: its group column, joined with the declared id when it ranks by it; the declared
    /// id alone; the whole record otherwise. A gap in either column is refused.
    /// </summary>
    /// <exception cref="InvalidOperationException">The step ranks by the declared id, and no id stands here.</exception>
    internal static RowGroup Of(Table table, IRanksRows step)
    {
        var id = !step.ById ? null
            : table.IdColumnInForce ?? throw new InvalidOperationException(
                "This step ranks by the declared id, and no id stands here: a step above it took the id column away. "
                + "Keep the id above this step, or do not ask to rank by it.");

        return step.Group.Length > 0 ? Joined(table, table[step.Group], id)
            : id is null ? new(table, string.Empty, null)
            : Named(table, id.Name, row => table.NameAt(id, row));
    }

    /// <summary>The rows of one group dealt together: the rows <paramref name="of"/> gives the same value, digested under <paramref name="name"/>.</summary>
    internal static RowGroup Named(Table table, string name, Func<int, string> of) => new(table, name, of);

    /// <summary>The rows in the order of a digest of the seed and the group each belongs to, the whole record breaking a tie; one group's rows side by side.</summary>
    internal int[] Ranked(IEnumerable<int> rows, int seed)
    {
        var ranked = rows.ToArray();
        var ranks = ranked.Select(row => Rank(row, seed)).ToArray();

        Array.Sort(ranks, ranked);

        return ranked;
    }

    /// <summary>Whether two rows deal together: the same group, or the same record.</summary>
    internal bool Together(int one, int other) =>
        _of is null ? _table.Identities[one].Key == _table.Identities[other].Key : _of(one) == _of(other);

    /// <summary>How many rows each group holds, one number a group.</summary>
    internal int[] Sizes()
    {
        var ranked = Ranked(Enumerable.Range(0, _table.RowCount), DeclaredSeeds.Deal);
        var sizes = new List<int>();

        // Ranked, the rows of one group stand side by side.
        for (var at = 0; at < ranked.Length; at++)
        {
            if (at > 0 && Together(ranked[at - 1], ranked[at]))
            {
                sizes[^1]++;
            }
            else
            {
                sizes.Add(1);
            }
        }

        return [.. sizes];
    }

    // The rows of a group, and beside an id every group an id's rows reach as well, named by the smallest name among them: the
    // smallest whatever order the rows came in, and the id's own name when the group is the id.
    private static RowGroup Joined(Table table, IColumn group, IColumn? id)
    {
        var groups = Enumerable.Range(0, table.RowCount).Select(row => table.NameAt(group, row)).ToArray();
        var root = Enumerable.Range(0, table.RowCount).ToArray();

        int Root(int row)
        {
            while (root[row] != row)
            {
                row = root[row] = root[root[row]];
            }

            return row;
        }

        string[][] joined = id is null ? [] : [groups, [.. Enumerable.Range(0, table.RowCount).Select(row => table.NameAt(id, row))]];

        foreach (var names in joined)
        {
            var first = new Dictionary<string, int>(StringComparer.Ordinal);

            for (var row = 0; row < names.Length; row++)
            {
                var one = Root(first.TryAdd(names[row], row) ? row : first[names[row]]);
                var other = Root(row);

                root[one] = root[other] = string.CompareOrdinal(groups[one], groups[other]) <= 0 ? one : other;
            }
        }

        return Named(table, group.Name, row => groups[Root(row)]);
    }

    private CompositeRank Rank(int row, int seed)
    {
        var record = _table.Identities[row].Key.Ranked(seed);

        return new CompositeRank(_of is null ? record : RowKey.Of([_name], [_of(row)]).Ranked(seed), record);
    }
}

/// <summary>
/// A deal at random: the keys a split writes it under — the seed, the test seed where the split takes one, and the fold — and
/// the one way the rows are dealt by it: each ranked by a seeded digest, the shares laid over that order, and a row that
/// belongs with the one before it kept in its part — then, with a test seed, the rows that learn dealt again by the seed, and
/// with a fold, cut into slices.
/// </summary>
/// <remarks>
/// The one deal every split at random makes, so the splits differ only in what holds rows together and in the words their keys
/// are said in; the order of every act is the order a split at random has always dealt in.
/// </remarks>
internal sealed class RowDeal
{
    private static readonly WholeNumberParameter RowSeed = new(
        "seed", "The number that makes the shuffle repeatable: the same seed deals the same rows the same way.", DeclaredSeeds.Deal);

    private readonly WholeNumberParameter _seed;
    private readonly WholeNumberParameter? _testSeed;

    // A seed is a whole number, so what leaving the test seed out means is a number no seed can be: below nought.
    private RowDeal(WholeNumberParameter seed, string? dealt)
    {
        _seed = seed;
        _testSeed = dealt is null ? null : new(
            "testSeed",
            $"The number that deals the {dealt} to be measured on, none or more. Given, those {dealt} are the same whatever the seed is, and the seed deals the rest. Left out, the seed deals every part.",
            99)
        {
            AtLeast = 0,
            LeftOut = -1,
        };
    }

    /// <summary>The deal of a split at random: rows, with a test seed.</summary>
    internal static RowDeal AtRandom { get; } = new(RowSeed, "rows");

    /// <summary>The deal of a split that keeps a mixture: rows, with no test seed.</summary>
    internal static RowDeal Stratified { get; } = new(RowSeed, null);

    /// <summary>The deal of a split in blocks of time: blocks, with a test seed.</summary>
    internal static RowDeal Blocked { get; } = new(
        new("seed", "The number that deals the blocks: the same seed deals the same blocks the same way.", DeclaredSeeds.Deal), "blocks");

    /// <summary>A deal as declared, its shares, its seed and its test seed checked.</summary>
    /// <exception cref="ArgumentException">The shares do not make a whole.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share, or the test seed is below nought.</exception>
    internal LockedDeal Required(LockedDeal deal) => deal with
    {
        Shares = SplitShares.Key.Require(deal.Shares),
        Seed = _seed.Require(deal.Seed),
        TestSeed = deal.TestSeed is { } locked ? _testSeed!.Require(locked) : null,
    };

    /// <summary>The deal a step's file names beside its shares, not yet checked.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The file names a fold it does not have.</exception>
    /// <exception cref="FormatException">The file names one of a fold's two keys without the other.</exception>
    internal LockedDeal Read(JsonElement step, SplitShares shares) =>
        new(shares, _seed.Read(step), _testSeed is { } testSeed && step.TryGetProperty(testSeed.Key, out _) ? testSeed.Read(step) : null, Fold.ReadFrom(step));

    /// <summary>The parameters of a step with the deal's keys added: the seed, the test seed where the step takes one, and the fold.</summary>
    internal StepParameters<TStep> WrittenIn<TStep>(StepParameters<TStep> parameters, Func<TStep, LockedDeal> deal)
        where TStep : IPipelineStep<TStep>
    {
        var seeded = parameters.With(_seed, step => deal(step).Seed);

        return Fold.Cut.WrittenIn(
            _testSeed is { } testSeed ? seeded.With(testSeed, step => deal(step).TestSeed ?? testSeed.LeftOut!.Value) : seeded,
            step => deal(step).Fold?.AsWritten);
    }

    /// <summary>Deals the rows into parts: one part per row, in row order.</summary>
    internal static Part[] Of(Table table, RowGroup group, LockedDeal deal) =>
        Into(new Part[table.RowCount], [.. Enumerable.Range(0, table.RowCount)], group, deal);

    /// <summary>Deals some of the rows into parts, apart from the others, writing their parts and handing them back.</summary>
    internal static Part[] Into(Part[] parts, int[] rows, RowGroup group, LockedDeal deal)
    {
        var first = group.Ranked(rows, deal.TestSeed ?? deal.Seed);

        deal.Shares.Over(rows.Length).Placed(first, parts);
        parts.KeptTogether(first, group.Together);

        if (deal.TestSeed is not null)
        {
            var left = parts.LearningRows(rows);
            var training = left.Count(parts.IsTraining);
            var again = group.Ranked(left, deal.Seed);

            for (var at = 0; at < again.Length; at++)
            {
                parts[again[at]] = at < training ? Part.Train : Part.Validation;
            }

            parts.KeptTogether(again, group.Together);
        }

        // The rows that learn, dealt again in the order the seed ranks them into slices: the fold's slice is validation and the
        // others are training, and a row that belongs with the one before it stays in its slice.
        if (deal.Fold is { } slice)
        {
            parts.Sliced(group.Ranked(parts.LearningRows(rows), deal.Seed), slice, group.Together);
        }

        return parts;
    }
}

/// <summary>What a deal at random is declared with: the shares, the seed, the test seed and the fold.</summary>
/// <param name="Shares">How much goes to each part.</param>
/// <param name="Seed">The number that deals the rows; the rows that learn, when a test seed is said.</param>
/// <param name="TestSeed">The number that deals the rows to be measured on, or nothing for the seed to deal every part.</param>
/// <param name="Fold">Which slice of the rows that learn is validation, or nothing for the rows cut once.</param>
internal readonly record struct LockedDeal(SplitShares Shares, int Seed, int? TestSeed, Fold? Fold);

/// <summary>
/// Putting a run of parts back onto the rows they belong to.
/// </summary>
internal static class SplitPlacement
{
    extension(Table table)
    {
        /// <summary>The column the schema says names each row, when it still stands; nothing when none does, or it was dropped.</summary>
        internal IColumn? IdColumnInForce => table.Id is { } id && table.Has(id) ? table[id] : null;

        /// <summary>The text a row holds in a column that names which rows belong together — the id, a split's group — refusing a gap.</summary>
        /// <param name="column">The column, as read off this table.</param>
        /// <param name="row">The row.</param>
        /// <returns>The text.</returns>
        /// <exception cref="InvalidOperationException">The row has no value there.</exception>
        /// <remarks>The one guard such a column is read through, so a split, a shuffle and the handover refuse a gap the same way.</remarks>
        internal string NameAt(IColumn column, int row) =>
            column.TextAt(row) ?? throw new InvalidOperationException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Row {table.Identities[row].Number} has no '{column.Name}': the column names which rows belong together, so a gap there is refused. Fill it in the rows, or drop the rows without one."));
    }

    extension(int[] ordered)
    {
        /// <summary>Deals the rows in the order given into so many pieces of about as many rows; a row that belongs with the one before it keeps its piece.</summary>
        /// <param name="pieces">How many pieces the rows are dealt into.</param>
        /// <param name="together">Whether a row belongs with the one before it: a copy of it, or the same moment.</param>
        /// <returns>The piece of every row, from nought, in the order given.</returns>
        internal int[] Pieces(int pieces, Func<int, int, bool> together)
        {
            var dealt = new int[ordered.Length];

            for (var at = 0; at < ordered.Length; at++)
            {
                dealt[at] = at > 0 && together(ordered[at - 1], ordered[at]) ? dealt[at - 1] : (int)((long)at * pieces / ordered.Length);
            }

            return dealt;
        }
    }

    extension(Part[] parts)
    {
        /// <summary>Gives every row the part of the row before it, when the two belong together.</summary>
        /// <param name="ordered">The rows in the order the parts were handed out.</param>
        /// <param name="together">Whether a row belongs with the one before it: the same row twice, the same moment.</param>
        internal void KeptTogether(int[] ordered, Func<int, int, bool> together)
        {
            for (var at = 1; at < ordered.Length; at++)
            {
                if (together(ordered[at - 1], ordered[at]))
                {
                    parts[ordered[at]] = parts[ordered[at - 1]];
                }
            }
        }

        /// <summary>Deals the rows that learn into slices in the order given: the fold's slice is validation and the others are training.</summary>
        /// <param name="ordered">The rows that learn, in the order the seed ranks them.</param>
        /// <param name="slice">Which slice is validation.</param>
        /// <param name="together">Whether a row is a copy of the one before it, which stays in its slice.</param>
        internal void Sliced(int[] ordered, Fold slice, Func<int, int, bool> together)
        {
            var slices = ordered.Pieces(slice.Pieces, together);

            for (var at = 0; at < ordered.Length; at++)
            {
                parts[ordered[at]] = slices[at] == slice.Index ? Part.Validation : Part.Train;
            }
        }

        /// <summary>Keeps the last moments of every part apart: before each line, and at the end.</summary>
        /// <param name="ordered">The rows in the order the parts were handed out.</param>
        /// <param name="gap">How many moments of each part are kept apart.</param>
        /// <param name="together">Whether a row belongs with the one before it: the same moment.</param>
        /// <remarks>Moments rather than rows, so a moment is kept apart whole, as a split keeps it whole.</remarks>
        internal void Gapped(int[] ordered, int gap, Func<int, int, bool> together)
        {
            var end = ordered.Length;

            while (end > 0)
            {
                var part = parts[ordered[end - 1]];
                var start = end - 1;

                while (start > 0 && parts[ordered[start - 1]] == part)
                {
                    start--;
                }

                var moments = 0;

                for (var at = end - 1; at >= start && moments < gap; at--)
                {
                    parts[ordered[at]] = Part.Gap;

                    // The row that begins its moment completes one moment kept apart.
                    if (at == start || !together(ordered[at - 1], ordered[at]))
                    {
                        moments++;
                    }
                }

                end = start;
            }
        }
    }

    extension(Part[] inOrder)
    {
        /// <summary>Lays a run of parts out over the rows in a given order.</summary>
        /// <param name="rows">The rows, in the order the parts should be handed out.</param>
        /// <param name="parts">The part of every row, written for the rows given.</param>
        /// <returns>The parts.</returns>
        internal Part[] Placed(int[] rows, Part[] parts)
        {
            for (var at = 0; at < rows.Length; at++)
            {
                parts[rows[at]] = inOrder[at];
            }

            return parts;
        }
    }
}
