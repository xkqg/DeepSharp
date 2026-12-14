// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;
using Slices = DeepSharp.Pipelines.Fold;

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
    private static readonly SplitSharesParameter SharesKey = new();

    private static readonly WholeNumberParameter SeedKey = new(
        "seed", "The number that makes the shuffle repeatable: the same seed deals the same rows the same way.", 20260923);

    // A seed is a whole number, so what leaving the key out means is a number no seed can be: below nought.
    private static readonly WholeNumberParameter TestSeedKey = new(
        "testSeed",
        "The number that deals the rows to be measured on, none or more. Given, those rows are the same whatever the seed is, and the seed deals the rest. Left out, the seed deals every part.",
        99)
    {
        AtLeast = 0,
        LeftOut = -1,
    };

    /// <summary>Declares a split at random.</summary>
    /// <param name="shares">How much goes to training, validation and test.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    public SplitAtRandomStep(SplitShares shares, int seed)
    {
        Shares = SharesKey.Require(shares);
        Seed = SeedKey.Require(seed);
    }

    /// <summary>Declares a split at random whose rows to be measured on are dealt by a number of their own.</summary>
    /// <param name="shares">How much goes to training, validation and test.</param>
    /// <param name="seed">The number that deals the rows the model learns from and chooses with.</param>
    /// <param name="testSeed">The number that deals the rows to be measured on, none or more.</param>
    /// <exception cref="ArgumentOutOfRangeException">The test seed is below nought.</exception>
    public SplitAtRandomStep(SplitShares shares, int seed, int testSeed)
        : this(shares, seed)
    {
        TestSeed = TestSeedKey.Require(testSeed);
    }

    /// <summary>Declares a split at random that cuts the rows that are neither test nor predict into folds, one of them validation.</summary>
    /// <param name="shares">How much goes to training and test; a validation share, which the fold has no use for, only adds to the rows that are cut.</param>
    /// <param name="seed">The number that deals the rows into slices.</param>
    /// <param name="testSeed">The number that deals the rows to be measured on, none or more; nothing, for the seed to deal them.</param>
    /// <param name="fold">Which slice is validation.</param>
    /// <exception cref="ArgumentOutOfRangeException">The test seed is below nought.</exception>
    public SplitAtRandomStep(SplitShares shares, int seed, int? testSeed, Fold fold)
        : this(shares, seed)
    {
        TestSeed = testSeed is { } locked ? TestSeedKey.Require(locked) : null;
        Fold = fold;
    }

    /// <inheritdoc />
    public static StepParameters<SplitAtRandomStep> Parameters { get; } = new StepParameters<SplitAtRandomStep>()
        .With(SharesKey, step => step.Shares)
        .With(SeedKey, step => step.Seed)
        .With(TestSeedKey, step => step.TestSeed ?? TestSeedKey.LeftOut!.Value)
        .With(Slices.FoldsKey, step => step.Fold?.Folds ?? 0)
        .With(Slices.FoldKey, step => step.Fold?.Index ?? -1)
        .With(Ranking.ByIdKey, step => step.ById);

    /// <summary>How much goes to training, validation and test.</summary>
    public SplitShares Shares { get; }

    /// <summary>The number that makes the shuffle repeatable.</summary>
    public int Seed { get; }

    /// <summary>The number that deals the rows to be measured on, or nothing when the seed deals every part.</summary>
    /// <remarks>
    /// Given, the rows to be measured on and the rows kept for predicting are the same whatever <see cref="Seed"/> is, and
    /// the seed deals what is left into training and validation.
    /// </remarks>
    public int? TestSeed { get; }

    /// <summary>Which slice of the rows that are neither test nor predict is validation; nothing when the rows are cut once, as the shares say.</summary>
    public Fold? Fold { get; }

    /// <summary>Whether this step ranks by the declared id rather than the whole record; set by the builder when the schema names one.</summary>
    public bool ById { get; init; }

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
    /// the schema names an id, every row of one id lands together instead, whatever columns are added or dropped.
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
        return new RowDeal((rows, seed) => table.Ranked(rows, seed, ById), (one, other) => table.Together(one, other, ById))
            .Dealt(table.RowCount, Shares, Seed, new LockedDeal(TestSeed, Fold));
    }

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The file gives a test seed below nought, or a fold it does not have.</exception>
    /// <exception cref="FormatException">The file names one of a fold's two keys without the other.</exception>
    public static SplitAtRandomStep ReadFrom(JsonElement element)
    {
        var step = Slices.ReadFrom(element) is { } folded
            ? new SplitAtRandomStep(SharesKey.Read(element), SeedKey.Read(element), element.TryGetProperty(TestSeedKey.Key, out _) ? TestSeedKey.Read(element) : null, folded)
            : element.TryGetProperty(TestSeedKey.Key, out _)
                ? new SplitAtRandomStep(SharesKey.Read(element), SeedKey.Read(element), TestSeedKey.Read(element))
                : new SplitAtRandomStep(SharesKey.Read(element), SeedKey.Read(element));

        return step with { ById = Ranking.ByIdKey.Read(element) };
    }
}
