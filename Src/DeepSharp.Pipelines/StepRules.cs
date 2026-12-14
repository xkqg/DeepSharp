// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// A declaration has at most one step of a kind: one source, one schema, one split, one output.
/// </summary>
/// <typeparam name="TStep">The kind there may be only one of.</typeparam>
/// <param name="what">What the kind is called, for the message.</param>
/// <remarks>
/// A second one was never an error before; it was ignored. The run took the first of each and the rest
/// were inert, so a file said one thing and the numbers came from another — and a second target was worse
/// than inert, because the first one was then handed to the model as a feature.
/// </remarks>
internal sealed class AtMostOne<TStep>(string what) : IDeclarationRule, IHoldsAtMostOne
    where TStep : IPipelineStep
{
    public Type Kind => typeof(TStep);

    public bool Holds(IPipelineStep step) => step is TStep;

    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var first = steps.FirstIndexOf<TStep>();

        for (var at = first + 1; first >= 0 && at < steps.Count; at++)
        {
            if (steps[at] is TStep)
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    $"a pipeline has one {what}, and this is a second one; the first is '{steps[first].Verb}' at step {first + 1}.");
            }
        }
    }
}

/// <summary>
/// Every step does something the run acts on, except an output that only names the answer, a report that only names
/// what a model's answers are measured by, and a step that only names the learner the pipeline is declared for.
/// </summary>
/// <remarks>
/// A step with no acting capability used to be carried along and ignored: it was in the file and in the
/// chain, and in nothing the pipeline did. Two capabilities on one step cannot compile outside this library,
/// so what this rule has left to find is a step that does nothing. Naming the answer, naming its measures and naming the
/// learner change no row, and each is read by what comes after the pipeline: the handover, the measures of a trained
/// model, and the package that trains it.
/// </remarks>
internal sealed class EveryStepActs : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not (IActsInAWalk or INamesTheAnswer or INamesTheMeasures or INamesTheLearner or CorrectStep))
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    "does nothing a pipeline runs: it opens no rows, declares no columns, adds, drops or orders "
                    + "nothing, divides nothing and learns nothing. A step says what it does by what it implements.");
            }
        }
    }
}

/// <summary>
/// The source, when a declaration names one, is its first step.
/// </summary>
/// <remarks>
/// Every other step works on the rows the source opens. A declaration that hands its rows in at run time
/// has no source at all, and starts at its schema.
/// </remarks>
internal sealed class TheSourceComesFirst : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var source = steps.FirstIndexOf<IOpensRows>();

        if (source > 0)
        {
            yield return new DeclarationFault(
                source, steps[source].Verb,
                "is where the rows come from, so it is the first step: nothing can work on rows before they are read.");
        }
    }
}
