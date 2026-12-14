// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Networks;

namespace DeepSharp.Tests.Backends.Contract;

/// <summary>
/// What an epoch is judged by: the validation loss, unless the run watches another number, each better the way its judge
/// says; early stopping waits on it, the best epoch is chosen by it, and a checkpoint goes on only under the judge it was taken
/// under.
/// </summary>
public abstract partial class LoopContract
{
    [Theory]
    [InlineData("loss")]
    [InlineData("turned")]
    public void EarlyStoppingByKerassDefaults_StopsAtTheFirstEpochThatDoesNotImprove(string judge)
    {
        // The training rows teach twice the input and the validation rows want minus twice it, so every epoch that learns the
        // one is worse at the other: the second epoch does not improve, and with no patience the run stops there — whether its
        // judge is the validation loss said aloud or that loss turned round and counted the higher the better. Judging changes
        // nothing the network learns, so each ends holding what the run that names no judge ends holding, to the bit.
        var today = new LayerStack(new Dense(1, 1, Draws()));
        var judged = new LayerStack(new Dense(1, 1, Draws()));
        var todays = StoppedEarly(today, new EarlyStopping());
        var history = StoppedEarly(judged, EarlyStoppingOf($"0 0 last {judge}")!);

        Assert.Equal(2, history.Epochs.Count);
        Assert.Equal(0, history.BestEpoch);
        Assert.Equal(Stopping.NoLongerImproving, history.Stopped);
        Assert.Equal(todays.Epochs.Select(epoch => epoch.ValidationLoss), history.Epochs.Select(epoch => epoch.ValidationLoss));
        Assert.Equal(history.Epochs.Select(epoch => judge == "turned" ? -epoch.ValidationLoss : epoch.ValidationLoss), history.Epochs.Select(epoch => epoch.Watched));
        Assert.Equal(Bits(today), Bits(judged));
    }

    [Fact]
    public void AJudgeWhoseNumberIsBetterHigher_StopsAtItsMaximum()
    {
        // The validation loss rises every epoch here, so a judge that counts it the higher the better finds every epoch better
        // than the one before: the run never stops early, and its best epoch is its last.
        var history = StoppedEarly(new LayerStack(new Dense(1, 1, Draws())), new EarlyStopping { Watching = new HigherLoss(turned: false) }, epochs: 4);

        Assert.Equal(4, history.Epochs.Count);
        Assert.Equal(history.Epochs.MaxBy(epoch => epoch.Watched)!.Number, history.BestEpoch);
        Assert.Equal(3, history.BestEpoch);
        Assert.Equal(Stopping.AllEpochsRan, history.Stopped);
    }

    [Fact]
    public void AJudgeWhoseNumberIsNotFinite_IsRefused_NamingTheEpochAndTheJudge()
    {
        var refused = Assert.Throws<InvalidOperationException>(
            () => StoppedEarly(new LayerStack(new Dense(1, 1, Draws())), new EarlyStopping { Watching = new NotANumber() }));

        Assert.Equal(
            "Epoch 1 is judged by nothing at all, which said NaN, not a finite number: no epoch can be judged by it.",
            refused.Message);
    }

    [Theory]
    [InlineData("10 0 best", "3 0 best", "whose early stopping had a patience of 10, and going on with a patience of 3 would stop it by another rule.")]
    [InlineData("10 0 best", "10 0.01 best",
        "whose early stopping counted a fall of more than 0 as better, and going on counting a fall of more than 0.01 as better would stop it by another rule.")]
    [InlineData("10 0 best", "10 0 last", "that ends holding its best epoch's weights, and going on without restoring them would end it holding its last.")]
    [InlineData("10 0 last", "10 0 best", "that ends holding its last epoch's weights, and going on restoring the best would end it holding its best epoch's.")]
    [InlineData("10 0 best", "none", "with early stopping, and going on without it would never stop it early.")]
    [InlineData("none", "10 0 best", "with no early stopping, and going on with early stopping would stop it by a rule it never ran under.")]
    [InlineData("10 0 best turned", "10 0 best",
        "whose epochs were judged by the validation loss turned round, and going on judging them by the validation loss would stop it and keep its best otherwise.")]
    [InlineData("10 0 best", "10 0 best turned",
        "whose epochs were judged by the validation loss, and going on judging them by the validation loss turned round would stop it and keep its best otherwise.")]
    public void AResumeUnderOtherEarlyStopping_IsRefused_NamingWhatDiffers(string taken, string handed, string says)
    {
        var kept = new List<Checkpoint>();
        var network = new LayerStack(new Dense(1, 1, Draws()));
        network.Compile(new Sgd(0.05), new MeanSquaredError())
            .Fit(Sloped(64, 2), Sloped(16, 2), new FitOptions(seed: 3) { Backend = _backend, Epochs = 2, EarlyStopping = EarlyStoppingOf(taken), Checkpoints = new Checkpoints(kept.Add) });

        var wrong = Assert.Throws<ArgumentException>(() => network.Compile(new Sgd(0.05), new MeanSquaredError())
            .Fit(Sloped(64, 2), Sloped(16, 2), new FitOptions(seed: 3) { Backend = _backend, Epochs = 4, EarlyStopping = EarlyStoppingOf(handed), ResumeFrom = kept[0] }));

        Assert.Equal($"The checkpoint was taken of a run {says} (Parameter 'options')", wrong.Message);
    }

    // A run on rows that teach twice the input, judged on rows that want minus twice it, under the early stopping handed.
    private History StoppedEarly(LayerStack network, EarlyStopping stopping, int epochs = 10) =>
        network.Compile(new Sgd(0.05), new MeanSquaredError())
            .Fit(Sloped(64, 2), Sloped(16, -2), new FitOptions(seed: 3) { Backend = _backend, Epochs = epochs, EarlyStopping = stopping });

    // Early stopping as a theory writes it: none, or its patience, its least fall that counts, whether the run ends holding its
    // best epoch or its last, and — where a fourth word says so — the judge it watches: the validation loss said aloud, or turned round.
    private static EarlyStopping? EarlyStoppingOf(string said) => said.Split(' ') switch
    {
        [var patience, var minDelta, var end, .. var judge] => new EarlyStopping
        {
            Patience = int.Parse(patience, CultureInfo.InvariantCulture),
            MinDelta = double.Parse(minDelta, CultureInfo.InvariantCulture),
            RestoreBest = end == "best",
            Watching = judge is ["turned"] ? new HigherLoss(turned: true) : new ValidationLossJudge(),
        },
        _ => null,
    };
}
