// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>
/// Split the rows at random, with a seed so it happens the same way every time.
/// </summary>
/// <remarks>
/// The right split for rows that do not depend on one another. The seed is part of the declaration rather
/// than something the fit discovers, because a split you cannot reproduce makes every number after it
/// unreproducible too.
/// </remarks>
public sealed record SplitAtRandomStep : ISplitStep, IRanksRows, IPipelineStep<SplitAtRandomStep>, IDescribesColumns
{
    private static readonly ColumnParameter GroupKey = new(
        "group",
        "The column that says which rows belong together: every row of one group lands in one part and one slice. Beside a declared id, an id and a group that share a row are dealt as one. Left out, rows are dealt one by one, or by the id.",
        ColumnKinds.Any);

    private readonly LockedDeal _deal;
    private readonly string _group = string.Empty;

    /// <summary>Declares a split at random.</summary>
    /// <param name="shares">How much goes to training, validation and test.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    public SplitAtRandomStep(SplitShares shares, int seed)
        : this(new LockedDeal(shares, seed, null, null))
    {
    }

    /// <summary>Declares a split at random whose rows to be measured on are dealt by a number of their own.</summary>
    /// <param name="shares">How much goes to training, validation and test.</param>
    /// <param name="seed">The number that deals the rows the model learns from and chooses with.</param>
    /// <param name="testSeed">The number that deals the rows to be measured on, none or more.</param>
    /// <exception cref="ArgumentOutOfRangeException">The test seed is below nought.</exception>
    public SplitAtRandomStep(SplitShares shares, int seed, int testSeed)
        : this(new LockedDeal(shares, seed, testSeed, null))
    {
    }

    /// <summary>Declares a split at random that cuts the rows that are neither test nor predict into folds, one of them validation.</summary>
    /// <param name="shares">How much goes to training and test; a validation share, which the fold has no use for, only adds to the rows that are cut.</param>
    /// <param name="seed">The number that deals the rows into slices.</param>
    /// <param name="testSeed">The number that deals the rows to be measured on, none or more; nothing, for the seed to deal them.</param>
    /// <param name="fold">Which slice is validation.</param>
    /// <exception cref="ArgumentOutOfRangeException">The test seed is below nought.</exception>
    public SplitAtRandomStep(SplitShares shares, int seed, int? testSeed, Fold fold)
        : this(new LockedDeal(shares, seed, testSeed, fold))
    {
    }

    private SplitAtRandomStep(LockedDeal deal) => _deal = RowDeal.AtRandom.Required(deal);

    /// <inheritdoc />
    public static StepParameters<SplitAtRandomStep> Parameters { get; } =
        RowDeal.AtRandom.WrittenIn(new StepParameters<SplitAtRandomStep>().With(SplitShares.Key, step => step.Shares), step => step._deal)
            .With(Ranking.ByIdKey, step => step.ById)
            .With(GroupKey, step => step.Group);

    /// <summary>How much goes to training, validation and test.</summary>
    public SplitShares Shares => _deal.Shares;

    /// <summary>The number that makes the shuffle repeatable.</summary>
    public int Seed => _deal.Seed;

    /// <summary>The number that deals the rows to be measured on, or nothing when the seed deals every part.</summary>
    /// <remarks>
    /// Given, the rows to be measured on and the rows kept for predicting are the same whatever <see cref="Seed"/> is, and
    /// the seed deals what is left into training and validation.
    /// </remarks>
    public int? TestSeed => _deal.TestSeed;

    /// <summary>Which slice of the rows that are neither test nor predict is validation; nothing when the rows are cut once, as the shares say.</summary>
    public Fold? Fold => _deal.Fold;

    /// <summary>Whether this step ranks by the declared id rather than the whole record; set by the builder when the schema names one.</summary>
    public bool ById { get; init; }

    /// <summary>The column that says which rows are dealt together, every row of one group in one part and one slice; empty when there is none.</summary>
    /// <remarks>
    /// Beside a declared id, the rows of one id land together as well: an id and a group that share a row are dealt as one, so a
    /// flock delivered on two days takes both days' groups with it. A gap in the column is refused, as a gap in the id is.
    /// </remarks>
    public string Group
    {
        get => _group;
        init => _group = GroupKey.Require(value);
    }

    /// <inheritdoc />
    IRanksRows IRanksRows.RankedById() => this with { ById = true };

    /// <inheritdoc />
    public static string Name => "split.atRandom";

    /// <inheritdoc />
    /// <remarks>The second version places rows by what they say, not where they stand.</remarks>
    public static int Since => 2;

    /// <inheritdoc />
    public static string Purpose => "Divides the rows at random, the same way every time for the same seed.";

    /// <inheritdoc />
    public string Verb => Name;

    /// <inheritdoc />
    public ColumnState After(ColumnState before) => before;

    /// <inheritdoc />
    /// <remarks>
    /// Each row is ranked by a digest of the seed and what the row says, so the same rows are dealt the same
    /// way whatever order they arrive in, and every copy of a repeated row lands where its first copy does. Where
    /// the schema names an id, every row of one id lands together instead, whatever columns are added or dropped; with a
    /// group, every row of one group does, and beside an id every row of an id and of the groups it reaches.
    /// With a test seed the rows are first dealt by that number alone and only the rows to be measured on and the
    /// rows kept for predicting are taken from it; the rows left are then ranked again by the seed and divided into
    /// training and validation in the numbers the first deal gave them. A digest ranks a row without regard to the
    /// rows around it, so a test seed equal to the seed leaves that second ranking in the order the first gave, and
    /// deals as no test seed does.
    /// </remarks>
    public Part[] Assign(Table table)
    {
        ArgumentNullException.ThrowIfNull(table);

        // A repeated record, or a repeated id when this step ranks by one, lands where its first copy does, in a part and in a slice.
        return RowDeal.Of(table, RowGroup.Of(table, this), _deal);
    }

    /// <inheritdoc />
    /// <remarks>
    /// With a group, how many groups were dealt — an id and the groups it joins counted as one — and the share of the rows the
    /// largest holds: a group larger than a part's share leaves that part further from its share, or empty.
    /// </remarks>
    public void Describe(Table table, IReadOnlyList<Part> parts, FittedStepValues seen)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(seen);

        if (Group.Length == 0)
        {
            return;
        }

        var sizes = RowGroup.Of(table, this).Sizes();

        seen.Learned("groups", sizes.Length);
        seen.Learned("groups.largest", (double)sizes.Max() / table.RowCount);
    }

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The file gives a test seed below nought, or a fold it does not have.</exception>
    /// <exception cref="FormatException">The file names one of a fold's two keys without the other.</exception>
    public static SplitAtRandomStep ReadFrom(JsonElement element) =>
        new SplitAtRandomStep(RowDeal.AtRandom.Read(element, SplitShares.Key.Read(element))) with { ById = Ranking.ByIdKey.Read(element), Group = GroupKey.Read(element) };
}
