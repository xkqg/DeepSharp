// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;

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

    private readonly LockedDeal _deal;

    /// <summary>Declares a split that keeps the mixture of a column.</summary>
    /// <param name="column">The column whose mixture is kept.</param>
    /// <param name="shares">How much goes to training, validation and test.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <exception cref="ArgumentException">The column has no name.</exception>
    public SplitStratifiedStep(string column, SplitShares shares, int seed)
        : this(column, new LockedDeal(shares, seed, null, null))
    {
    }

    /// <summary>Declares a split that keeps the mixture of a column in every part and cuts the learning rows into folds.</summary>
    /// <param name="column">The column whose mixture is kept.</param>
    /// <param name="shares">How much goes to training and test; a validation share, which the fold has no use for, only adds to the rows that are cut.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <param name="fold">Which slice of each group is validation.</param>
    /// <exception cref="ArgumentException">The column has no name.</exception>
    public SplitStratifiedStep(string column, SplitShares shares, int seed, Fold fold)
        : this(column, new LockedDeal(shares, seed, null, fold))
    {
    }

    private SplitStratifiedStep(string column, LockedDeal deal)
    {
        Column = ColumnKey.Require(column);
        _deal = RowDeal.Stratified.Required(deal);
    }

    /// <inheritdoc />
    public static StepParameters<SplitStratifiedStep> Parameters { get; } =
        RowDeal.Stratified.WrittenIn(new StepParameters<SplitStratifiedStep>().With(ColumnKey, step => step.Column).With(SplitShares.Key, step => step.Shares), step => step._deal)
            .With(Ranking.ByIdKey, step => step.ById);

    /// <summary>The column whose mixture is kept the same in every part.</summary>
    public string Column { get; }

    /// <summary>Which slice of each group of the rows that are neither test nor predict is validation; nothing when the rows are cut once.</summary>
    public Fold? Fold => _deal.Fold;

    /// <summary>How much goes to training, validation and test.</summary>
    public SplitShares Shares => _deal.Shares;

    /// <summary>The number that makes the shuffle repeatable.</summary>
    public int Seed => _deal.Seed;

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
        var group = RowGroup.Of(table, this);
        var parts = new Part[table.RowCount];

        // A gap in the column is a value of its own, its rows dealt apart as every other value's are.
        foreach (var stratum in Enumerable.Range(0, table.RowCount).GroupBy(row => column.TextAt(row) ?? "\u0000missing").OrderBy(stratum => stratum.Key, StringComparer.Ordinal))
        {
            RowDeal.Into(parts, [.. stratum], group, _deal);
        }

        return parts;
    }

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    public static SplitStratifiedStep ReadFrom(JsonElement element) =>
        new SplitStratifiedStep(ColumnKey.Read(element), RowDeal.Stratified.Read(element, SplitShares.Key.Read(element))) with { ById = Ranking.ByIdKey.Read(element) };
}
