// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Runtime.ExceptionServices;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>One network of a <see cref="JointFit"/>: what it learns from, the rows it is judged on, and how its own run goes.</summary>
/// <param name="Network">The network.</param>
/// <param name="Train">The rows it learns from.</param>
/// <param name="Validation">The rows it is judged on and never trained on: rows it did not learn from.</param>
/// <param name="Options">
/// Its run — its seed, its epochs, its batches, its engine — as a fit of it alone would take it; its stopping is the joint fit's,
/// so the options say none of their own.
/// </param>
public sealed record JointMember(CompiledNetwork Network, TrainingData Train, TrainingData Validation, FitOptions Options);

/// <summary>
/// Several networks trained side by side, epoch by epoch, judged together once every one has stepped an epoch, and stopped
/// together: an ensemble stopped on the score of all its members rather than each member on its own.
/// </summary>
/// <remarks>
/// <para>
/// Each member trains on its own rows exactly as a fit of it alone would — its own seed, shuffle, batches, optimizer and engine — so
/// what a member learns depends on its own rows and nothing else; only the epoch the members stop at, and the epoch each ends
/// holding, are the joint fit's. Every epoch the members step on threads of their own, as many at once as
/// <see cref="Parallelism"/> says, and only once all have is the judge asked, on the calling thread, with every member holding
/// what it is judged by: its averages, where its run judges by them.
/// </para>
/// <para>
/// There is one judgement, made by the stopping's <see cref="EarlyStopping.Watching"/> of every member together; with
/// <see cref="EarlyStopping.RestoreBest"/>, each member ends holding what it held at the end of the best epoch of all of them.
/// The members are stepped alike whatever the parallelism, so the fit is the one that steps them one at a time, to the last bit.
/// </para>
/// </remarks>
public sealed class JointFit
{
    private readonly IReadOnlyList<JointMember> _members;
    private readonly EarlyStopping _stopping;
    private readonly int _parallelism = 1;

    /// <summary>Declares a joint fit of its members, judged and stopped together.</summary>
    /// <param name="members">The networks, at least one, each with its rows and its run.</param>
    /// <param name="stopping">When the members stop together, and what they are judged by together.</param>
    /// <exception cref="ArgumentNullException">There are no members, or no stopping.</exception>
    /// <exception cref="ArgumentException">
    /// There are none; a member has no validation rows to be judged on, says an early stopping of its own, keeps checkpoints or goes
    /// on from one, or runs another number of epochs than the first.
    /// </exception>
    public JointFit(IReadOnlyList<JointMember> members, EarlyStopping stopping)
    {
        ArgumentNullException.ThrowIfNull(members);
        ArgumentNullException.ThrowIfNull(stopping);

        if (members.Count == 0)
        {
            throw new ArgumentException("A joint fit fits at least one network.", nameof(members));
        }

        for (var at = 0; at < members.Count; at++)
        {
            if (Refusal(members[at], members[0].Options.Epochs) is { } refusal)
            {
                throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"Member {at + 1} {refusal}"), nameof(members));
            }
        }

        _members = members;
        _stopping = stopping;
    }

    /// <summary>How many members step an epoch at once, each on a thread of its own; one, unless said, which steps them one at a time on the calling thread.</summary>
    /// <exception cref="ArgumentOutOfRangeException">It is below one.</exception>
    public int Parallelism
    {
        get => _parallelism;
        init => _parallelism = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "Members are stepped at least one at a time.");
    }

    /// <summary>Trains the members side by side, epoch by epoch, until the stopping ends them all or every epoch has run.</summary>
    /// <returns>What each member's run did, in the order of the members; every one with the same best epoch, the same epoch held and the same reason it stopped.</returns>
    /// <exception cref="InvalidOperationException">As <see cref="CompiledNetwork.Fit"/> refuses a member's run, or the judge says a number that is not finite.</exception>
    /// <exception cref="OperationCanceledException">A member's cancellation was cancelled.</exception>
    /// <remarks>A failure of a member is thrown once every member has ended its epoch, the first member's first.</remarks>
    public IReadOnlyList<History> Run()
    {
        CompiledNetwork.Run[] runs = [.. _members.Select(member => member.Network.Begun(member.Train, member.Validation, member.Options))];
        var best = new IReadOnlyDictionary<string, Tensor>?[runs.Length];
        Judgement? judgement = null;

        for (var number = 0; number < _members[0].Options.Epochs && judgement is not { Stops: true }; number++)
        {
            Stepped(runs, number);

            var judged = _stopping.Watching.Finite(Together(runs, 0), number);

            judgement = Judgement.Next(judgement, number, judged, _stopping);

            var improved = judgement.BestEpoch == number;

            for (var at = 0; at < runs.Length; at++)
            {
                runs[at].Rejudged(judged);
                best[at] = improved && _stopping.RestoreBest ? runs[at].SlotsJudged() : best[at];
                runs[at].Heard(judgement, improved);
            }
        }

        return [.. runs.Select((run, at) => run.Ended(judgement! with { BestSlots = best[at] }, _stopping))];
    }

    // What keeps a member out of a joint fit, said after its place; nothing for a member that may join.
    private static string? Refusal(JointMember member, int epochs) =>
        member.Validation is not { Count: > 0 } ? "has no validation rows, and a joint fit judges every member by its own."
        : member.Options.EarlyStopping is not null ? "says an early stopping of its own, and a joint fit stops its members together, by the stopping it is given: leave it out of the member's options."
        : member.Options.Checkpoints is not null || member.Options.ResumeFrom is not null ? "keeps checkpoints or goes on from one, and a joint fit has one judgement of all its members: it keeps none, and goes on from none."
        : member.Options.Epochs != epochs ? $"runs {member.Options.Epochs} epochs and member 1 runs {epochs}: the members of a joint fit step every epoch together."
        : null;

    // Every member's epoch stepped, as many at once as the parallelism says, each into its own run; a failure is thrown once every
    // member has ended, the first member's first.
    private void Stepped(CompiledNetwork.Run[] runs, int number)
    {
        var failures = new ExceptionDispatchInfo?[runs.Length];

        Parallel.For(0, runs.Length, new ParallelOptions { MaxDegreeOfParallelism = _parallelism }, at =>
        {
            try
            {
                runs[at].Stepped(number);
            }
            catch (Exception failed)
            {
                failures[at] = ExceptionDispatchInfo.Capture(failed);
            }
        });

        failures.FirstOrDefault(failure => failure is not null)?.Throw();
    }

    // The judge asked with every member holding what it is judged by: each member's averages swapped in around the next one's.
    private double Together(CompiledNetwork.Run[] runs, int at) =>
        at == runs.Length
            ? _stopping.Watching.Judged([.. runs.Select(run => run.Member)])
            : runs[at].WhileJudged(() => Together(runs, at + 1));
}
