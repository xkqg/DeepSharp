// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;
using Slices = DeepSharp.Pipelines.Fold;

namespace DeepSharp.Pipelines;

/// <summary>
/// Split the rows at random, keeping the mixture of one column the same in every part.
/// </summary>
/// <remarks>
/// The right split when an answer is rare. A plain shuffle can leave a class almost absent from validation,
/// and a model measured there is measured on nothing much; this deals each group out separately so every
/// part looks like the whole.
/// </remarks>
public sealed record SplitStratifiedStep : ISplitStep, IRanksRows, IPipelineStep<SplitStratifiedStep>, IDescribesColumns
{
    private static readonly ColumnParameter ColumnKey = new(
        "column", "The column whose mixture of values is kept the same in every part.", "class", ColumnKinds.Any);

    private static readonly SplitSharesParameter SharesKey = new();

    private static readonly WholeNumberParameter SeedKey = new(
        "seed", "The number that makes the shuffle repeatable: the same seed deals the same rows the same way.", 20260923);

    /// <summary>Declares a split that keeps the mixture of a column.</summary>
    /// <param name="column">The column whose mixture is kept.</param>
    /// <param name="shares">How much goes to training, validation and test.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <exception cref="ArgumentException">The column has no name.</exception>
    public SplitStratifiedStep(string column, SplitShares shares, int seed)
    {
        Column = ColumnKey.Require(column);
        Shares = SharesKey.Require(shares);
        Seed = SeedKey.Require(seed);
    }

    /// <summary>Declares a split that keeps the mixture of a column in every part and cuts the learning rows into folds.</summary>
    /// <param name="column">The column whose mixture is kept.</param>
    /// <param name="shares">How much goes to training and test; a validation share, which the fold has no use for, only adds to the rows that are cut.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <param name="fold">Which slice of each group is validation.</param>
    /// <exception cref="ArgumentException">The column has no name.</exception>
    public SplitStratifiedStep(string column, SplitShares shares, int seed, Fold fold)
        : this(column, shares, seed)
    {
        Fold = fold;
    }

    /// <inheritdoc />
    public static StepParameters<SplitStratifiedStep> Parameters { get; } = new StepParameters<SplitStratifiedStep>()
        .With(ColumnKey, step => step.Column)
        .With(SharesKey, step => step.Shares)
        .With(SeedKey, step => step.Seed)
        .With(Slices.FoldsKey, step => step.Fold?.Folds ?? 0)
        .With(Slices.FoldKey, step => step.Fold?.Index ?? -1)
        .With(Ranking.ByIdKey, step => step.ById);

    /// <summary>The column whose mixture is kept the same in every part.</summary>
    public string Column { get; }

    /// <summary>Which slice of each group of the rows that are neither test nor predict is validation; nothing when the rows are cut once.</summary>
    public Fold? Fold { get; }

    /// <summary>How much goes to training, validation and test.</summary>
    public SplitShares Shares { get; }

    /// <summary>The number that makes the shuffle repeatable.</summary>
    public int Seed { get; }

    /// <summary>Whether this step ranks by the declared id rather than the whole record; set by the builder when the schema names one.</summary>
    public bool ById { get; init; }

    /// <inheritdoc />
    IRanksRows IRanksRows.RankedById() => this with { ById = true };

    /// <inheritdoc />
    public static string Name => "split.stratified";

    /// <inheritdoc />
    /// <remarks>The second version places rows by what they say, not where they stand.</remarks>
    public static int Since => 2;

    /// <inheritdoc />
    public static string Purpose => "Divides the rows at random while keeping the mixture of one column the same in every part.";

    /// <inheritdoc />
    public string Verb => Name;

    /// <inheritdoc />
    public ColumnState After(ColumnState before) => before;

    /// <inheritdoc />
    /// <remarks>
    /// Within each group, each row is ranked by a digest of the seed and what the row says, so the same rows
    /// are dealt the same way whatever order they arrive in, and every copy of a repeated row — which is in the
    /// same group, holding the same value — lands where its first copy does. Where the schema names an id, every
    /// row of one id that falls in the same group lands together instead.
    /// </remarks>
    public Part[] Assign(Table table)
    {
        ArgumentNullException.ThrowIfNull(table);

        var column = table[Column];
        var parts = new Part[table.RowCount];

        var groups = Enumerable.Range(0, table.RowCount)
            .GroupBy(row => column.TextAt(row) ?? "\u0000missing")
            .OrderBy(group => group.Key, StringComparer.Ordinal);

        foreach (var ranked in groups.Select(group => table.Ranked(group, Seed, ById)))
        {
            var share = Shares.Over(ranked.Length);

            for (var at = 0; at < ranked.Length; at++)
            {
                parts[ranked[at]] = share[at];
            }

            parts.KeptTogether(ranked, (one, other) => table.Together(one, other, ById));

            if (Fold is { } slice)
            {
                parts.Sliced(parts.LearningRows(ranked), slice, (one, other) => table.Together(one, other, ById));
            }
        }

        return parts;
    }

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    public static SplitStratifiedStep ReadFrom(JsonElement element)
    {
        var step = Slices.ReadFrom(element) is { } folded
            ? new SplitStratifiedStep(ColumnKey.Read(element), SharesKey.Read(element), SeedKey.Read(element), folded)
            : new SplitStratifiedStep(ColumnKey.Read(element), SharesKey.Read(element), SeedKey.Read(element));

        return step with { ById = Ranking.ByIdKey.Read(element) };
    }
}
