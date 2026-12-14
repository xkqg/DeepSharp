// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class PipelineBuilder
{
    /// <summary>Splits the rows by where they sit in time, and opens the half of the chain that learns.</summary>
    /// <param name="column">The column that says when a row happened.</param>
    /// <param name="train">The share the model learns from.</param>
    /// <param name="validation">The share used while choosing between models; none, unless you say.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <exception cref="ArgumentException">The column has no name, or the shares ask for more than there is.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split.</exception>
    /// <remarks>
    /// The earliest rows to learn from, the latest to be measured on, which is the only honest division for
    /// data that arrives in order. The share to be measured on is never written down: it is what is left
    /// once training, validation and anything held back to predict on have been taken, so nothing can add
    /// up to more than everything there is. <c>80, 10</c> and <c>0.80, 0.10</c> say the same thing.
    /// </remarks>
    public FittingBuilder SplitByTime(string column, double train, double validation = 0) =>
        Divided(new SplitByTimeStep(column, _held.Of(train, validation)));

    /// <summary>Splits the rows by where they sit in time, keeping the last moments of every part apart.</summary>
    /// <param name="column">The column that says when a row happened.</param>
    /// <param name="train">The share the model learns from.</param>
    /// <param name="validation">The share used while choosing between models; nought for none.</param>
    /// <param name="gap">How many of the last moments of every part are kept apart: at least as many as the rows an answer reads ahead.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <exception cref="ArgumentException">The column has no name, or the shares ask for more than there is.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share, or the gap is below nought.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split.</exception>
    /// <remarks>
    /// For an answer read from later rows: without a gap, the last training rows learn their answers from the rows a
    /// model is measured on. The rows kept apart are fitted on by nothing and handed to nothing.
    /// </remarks>
    public FittingBuilder SplitByTime(string column, double train, double validation, int gap) =>
        Divided(new SplitByTimeStep(column, _held.Of(train, validation), gap));

    /// <summary>Splits the rows at random, and opens the half of the chain that learns.</summary>
    /// <param name="train">The share the model learns from.</param>
    /// <param name="validation">The share used while choosing between models; none, unless you say.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <remarks>
    /// The right split for rows that do not depend on one another. The share to be measured on is worked
    /// out rather than written, as it is everywhere here.
    /// </remarks>
    public FittingBuilder SplitAtRandom(double train, double validation = 0, int seed = DeclaredSeeds.Deal) =>
        Divided(new SplitAtRandomStep(_held.Of(train, validation), seed));

    /// <summary>Splits the rows at random with the rows to be measured on dealt by a number of their own.</summary>
    /// <param name="train">The share the model learns from.</param>
    /// <param name="validation">The share used while choosing between models; none, unless you say.</param>
    /// <param name="seed">The number that deals the rows the model learns from and chooses with.</param>
    /// <param name="testSeed">The number that deals the rows to be measured on, none or more.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <remarks>
    /// The rows to be measured on are the same rows whatever the seed is, so a search that tries many seeds,
    /// to see how much a result owes to the luck of the deal, measures every trial on the rows no trial learned from.
    /// </remarks>
    public FittingBuilder SplitAtRandom(double train, double validation, int seed, int testSeed) =>
        Divided(new SplitAtRandomStep(_held.Of(train, validation), seed, testSeed));

    /// <summary>Splits the rows at random, every row of one group in one part.</summary>
    /// <param name="train">The share the model learns from.</param>
    /// <param name="validation">The share used while choosing between models.</param>
    /// <param name="group">The column that says which rows belong together: the rows of one producer on one day.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <remarks>
    /// For rows that share an error no column explains: measured on rows of a group it learned from, a model looks better than it
    /// will on the next group. Beside a declared id, an id and a group that share a row are dealt as one.
    /// </remarks>
    public FittingBuilder SplitAtRandom(double train, double validation, string group, int seed = DeclaredSeeds.Deal) =>
        Divided(new SplitAtRandomStep(_held.Of(train, validation), seed) { Group = group });

    /// <summary>Splits at random so that the rows that are neither test nor predict are cut into slices, one of them validation.</summary>
    /// <param name="train">The share the rows that learn and are chosen with make of all of them.</param>
    /// <param name="fold">Which slice is validation, of how many.</param>
    /// <param name="seed">The number that deals the rows into slices and, unless a test seed says otherwise, into test.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <remarks>
    /// A small table is measured by the luck of one deal; folds measure it by every row being validation once. Every fold is a
    /// pipeline of its own: build one for each index, and the test rows are the same on all of them.
    /// </remarks>
    public FittingBuilder SplitAtRandom(double train, Fold fold, int seed = DeclaredSeeds.Deal) =>
        Divided(new SplitAtRandomStep(_held.Of(train), seed, null, fold));

    /// <summary>Splits at random into folds, the rows to be measured on dealt by a number of their own.</summary>
    /// <param name="train">The share the rows that learn and are chosen with make of all of them.</param>
    /// <param name="fold">Which slice is validation, of how many.</param>
    /// <param name="seed">The number that deals the rows into slices.</param>
    /// <param name="testSeed">The number that deals the rows to be measured on.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    public FittingBuilder SplitAtRandom(double train, Fold fold, int seed, int testSeed) =>
        Divided(new SplitAtRandomStep(_held.Of(train), seed, testSeed, fold));

    /// <summary>Splits at random into folds, every row of one group in one part and one slice.</summary>
    /// <param name="train">The share the rows that learn and are chosen with make of all of them.</param>
    /// <param name="fold">Which slice is validation, of how many.</param>
    /// <param name="group">The column that says which rows belong together.</param>
    /// <param name="seed">The number that deals the rows into slices and into test.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    public FittingBuilder SplitAtRandom(double train, Fold fold, string group, int seed = DeclaredSeeds.Deal) =>
        Divided(new SplitAtRandomStep(_held.Of(train), seed, null, fold) { Group = group });

    /// <summary>Splits at random into folds while keeping the mixture of one column the same in every part and every slice.</summary>
    /// <param name="column">The column whose mixture is kept.</param>
    /// <param name="train">The share the rows that learn and are chosen with make of all of them.</param>
    /// <param name="fold">Which slice of each group is validation, of how many.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    public FittingBuilder SplitStratified(string column, double train, Fold fold, int seed = DeclaredSeeds.Deal) =>
        Divided(new SplitStratifiedStep(column, _held.Of(train), seed, fold));

    /// <summary>Splits by time so that the cut between training and validation stands at one of several places.</summary>
    /// <param name="column">The column that says when a row happened.</param>
    /// <param name="train">The share the rows that learn and are chosen with make of all of them; the rest is test.</param>
    /// <param name="origin">Which place the cut stands at, of how many.</param>
    /// <param name="gap">How many of the last moments of training and of validation are kept apart; none, unless said.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <remarks>
    /// A series is measured as forecasting is by moving the cut forward and fitting again: every origin is a pipeline of its own,
    /// whose training rows are the earlier blocks and whose validation rows are the next, and the test rows are one block at the end.
    /// </remarks>
    public FittingBuilder SplitByTime(string column, double train, Origin origin, int gap = 0) =>
        Divided(new SplitByTimeStep(column, _held.Of(train), gap, origin));

    /// <summary>Splits at random while keeping the mixture of one column the same in every part.</summary>
    /// <param name="column">The column whose mixture is kept.</param>
    /// <param name="train">The share the model learns from.</param>
    /// <param name="validation">The share used while choosing between models; none, unless you say.</param>
    /// <param name="seed">The number that makes the shuffle repeatable.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <remarks>The right split when an answer is rare enough that a plain shuffle could lose it.</remarks>
    public FittingBuilder SplitStratified(
        string column, double train, double validation = 0, int seed = DeclaredSeeds.Deal) =>
        Divided(new SplitStratifiedStep(column, _held.Of(train, validation), seed));

    /// <summary>Splits the rows in blocks of time dealt at random, leaving the training rows near a measured row out of the training.</summary>
    /// <param name="column">The column that says when a row happened: a moment.</param>
    /// <param name="train">The share the model learns from, counted in rows.</param>
    /// <param name="validation">The share used while choosing between models; with a fold, the slice is validation and this only adds to the rows that are cut.</param>
    /// <param name="deal">How many days a block holds and how far the embargo reaches — <c>new BlockedDeal(Days: 7, EmbargoDays: 14)</c> — and, when said, the seed, a test seed and a fold.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <exception cref="ArgumentException">The column has no name, or the shares ask for more than there is.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share, a block holds no day, or the embargo is below nothing.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split.</exception>
    /// <remarks>
    /// The split for rows that follow one another in time when one deal is not enough: whole blocks are dealt at random, so
    /// a test row has no training rows of its own block on either side of it, and the training rows within the embargo of a
    /// row measured on stand in the gap, fitted on by nothing and counted in the fit. <see cref="SplitBlockedStep"/> says
    /// the rest.
    /// </remarks>
    public FittingBuilder SplitBlocked(string column, double train, double validation, BlockedDeal deal) =>
        Divided(new SplitBlockedStep(column, _held.Of(train, validation), deal));

    /// <summary>Splits the rows by a split of your own, and opens the half of the chain that learns.</summary>
    /// <param name="split">The split: a step that divides the rows, from another package or written by you.</param>
    /// <returns>The builder that offers the steps which are fitted on the training rows.</returns>
    /// <exception cref="ArgumentNullException">There is no split.</exception>
    /// <exception cref="InvalidOperationException">This builder has already been split, or a share is held back to predict or to calibrate on.</exception>
    /// <exception cref="DeclarationException">The split cannot stand here.</exception>
    /// <remarks>
    /// The door every split comes through, this library's own among them, so a split of yours is held to what every split is:
    /// ranked by the declared id where it ranks rows, and what it hands back checked when the rows are divided — one part a
    /// row, none of them undivided, a record and its copies in one part, and rows to learn from. A share held back with
    /// <see cref="Predict"/> or <see cref="Calibrate"/> is given to a split this library writes, so it is refused beside one of
    /// yours. A file that names your verb is read back once the verb is registered with the catalog that reads it.
    /// </remarks>
    public FittingBuilder Split(ISplitStep split)
    {
        ArgumentNullException.ThrowIfNull(split);
        ThrowIfSplit();
        _held.ThrowIfHeldFrom(split.Verb);

        return Divided(split);
    }

    private void ThrowIfSplit()
    {
        // Holding on to this builder after splitting used to let a feature be declared into the same list,
        // after the split — the leak arriving from the side — and a second split made one declaration that
        // claimed to divide the rows twice. Two pipelines are two chains, said out loud.
        if (_chain.Split)
        {
            throw new InvalidOperationException(
                "This pipeline has been split; carry on with the builder the split handed back, "
                + "or start another pipeline for a second arrangement.");
        }
    }

    // The one way the rows are divided: the step ranked by the declared id where it ranks rows, held to the rules a
    // declaration keeps, and the half that learns handed back on the same steps.
    private FittingBuilder Divided(ISplitStep step)
    {
        ThrowIfSplit();
        _chain.Add(step.RankedWhereAnIdStands(_chain.Steps));

        return new FittingBuilder(_chain, FeaturesLandIn);
    }
}
