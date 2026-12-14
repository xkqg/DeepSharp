// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// One thing wrong with a declaration, and the step it is wrong at.
/// </summary>
/// <param name="At">The step's place in the declaration, counting from nought as <see cref="PipelineDeclaration.Steps"/> does.</param>
/// <param name="Verb">The verb of the step at that place.</param>
/// <param name="Message">What is wrong, in the words a person reads it in.</param>
/// <remarks>
/// A declaration reports every fault it has at once rather than the first one it meets: somebody handed one
/// fault at a time, five times over, stops using the thing. The place is what lets a notebook put the fault
/// on the block it belongs to.
/// </remarks>
public readonly record struct DeclarationFault(int At, string Verb, string Message)
{
    /// <summary>The fault as it is read: which step, counting from one, and what is wrong with it.</summary>
    /// <returns>The step, its verb and the message.</returns>
    public override string ToString() => $"Step {At + 1}, '{Verb}': {Message}";
}

/// <summary>
/// A declaration that breaks a rule every declaration keeps, or does not fit the rows it is run over, with
/// every fault it has.
/// </summary>
/// <remarks>
/// An <see cref="InvalidOperationException"/>, because that is what a declaration refusing its steps has
/// always thrown; the faults come with it as data, so a notebook can put each one on the block it belongs to
/// and a file door can put each one at its line, without reading the message apart.
/// </remarks>
public sealed class DeclarationException : InvalidOperationException
{
    /// <summary>A refusal carrying every fault the steps have.</summary>
    /// <param name="faults">The faults, in the order of the steps they are at.</param>
    public DeclarationException(IReadOnlyList<DeclarationFault> faults)
        : base(string.Join(Environment.NewLine, faults ?? throw new ArgumentNullException(nameof(faults)))) =>
        Faults = faults;

    /// <summary>Every fault, in the order of the steps they are at.</summary>
    public IReadOnlyList<DeclarationFault> Faults { get; }
}

/// <summary>
/// What asking whether steps are a declaration came to: the declaration they make, or every rule they break.
/// </summary>
/// <param name="Declaration">The declaration, when the steps keep every rule; nothing when they do not.</param>
/// <param name="Faults">Every fault, each with the step it is at; none when the steps are a declaration.</param>
/// <remarks>
/// The answer of <see cref="PipelineDeclaration.Try"/>, which is the one door that decides it. A notebook reading its blocks,
/// a take-over listing what it changes and a list's boxes each want one of the two halves, or both; the rules were asked once.
/// </remarks>
public readonly record struct DeclarationAttempt(PipelineDeclaration? Declaration, IReadOnlyList<DeclarationFault> Faults);

/// <summary>
/// Something every declaration has to be true of, whichever door it came through.
/// </summary>
internal interface IDeclarationRule
{
    /// <summary>Every place these steps break the rule.</summary>
    /// <param name="steps">The steps, in the order they were written.</param>
    /// <returns>One fault per step that breaks it; none when the steps keep it.</returns>
    IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps);
}

/// <summary>
/// A rule that limits a declaration to one step of a kind, and so says which kind a step is the one of.
/// </summary>
internal interface IHoldsAtMostOne
{
    /// <summary>The capability a step has to be of the kind.</summary>
    Type Kind { get; }

    /// <summary>Whether a step is of the kind.</summary>
    /// <param name="step">The step.</param>
    /// <returns><see langword="true"/> when the step is of the kind, so a declaration holds one other of it at most.</returns>
    bool Holds(IPipelineStep step);
}
