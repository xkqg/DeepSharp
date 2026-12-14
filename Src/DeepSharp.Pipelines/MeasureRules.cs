// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// A report measures the parts a split makes, so a pipeline with a report divides its rows.
/// </summary>
/// <remarks>
/// Rows nothing divides are neither the rows a model learns from nor the rows it is chosen or tested on, so a report over
/// them would name measures no part could ever be measured by.
/// </remarks>
internal sealed class AReportMeasuresDividedRows : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        if (steps.FirstIndexOf<ISplitStep>() >= 0)
        {
            yield break;
        }

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is INamesTheMeasures)
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    "measures a model on the parts a split divides the rows into, and this pipeline never divides them: split the rows above it.");
            }
        }
    }
}

/// <summary>
/// A measure that counts classes is named only where the output's answers can be classes.
/// </summary>
/// <remarks>
/// A share of a whole and a return are amounts: an accuracy of shares would count how often a share came out at exactly
/// nought or one, which says nothing about the model. The output says whether its answers can be classes, so an output
/// another package brings says it too.
/// </remarks>
internal sealed class ClassesAreCountedWhereTheAnswersAreClasses : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        if (steps.FirstOf<INamesTheAnswer>() is not { } output || output.Takes(MetricFamily.Classes))
        {
            yield break;
        }

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not INamesTheMeasures report || !report.Metrics.Any(MetricExtensions.CountsClasses))
            {
                continue;
            }

            yield return new DeclarationFault(
                at, steps[at].Verb,
                $"counts classes with {report.Metrics.Where(MetricExtensions.CountsClasses).Listed()}, and the answers '{output.Verb}' "
                + $"names are amounts, not classes of nought or one: measure them with rmse, mae or r2{output.SharesMeasured()}.");
        }
    }
}

/// <summary>
/// A measure of shares is named only where the output's answers are shares of a whole, and one that follows their order
/// only where they are in one.
/// </summary>
/// <remarks>
/// A divergence of a price from a prediction, or a distance along an order the bands do not have, is a number that means
/// nothing; the output says whether its answers are shares in an order, so an output another package brings says it too.
/// </remarks>
internal sealed class SharesAreMeasuredWhereTheAnswersAreShares : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        if (steps.FirstOf<INamesTheAnswer>() is not { } output)
        {
            yield break;
        }

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not INamesTheMeasures report)
            {
                continue;
            }

            if (report.Metrics.Where(metric => metric.Family() == MetricFamily.OrderedShares).ToArray() is [_, ..] ordered && !output.Takes(MetricFamily.OrderedShares))
            {
                yield return new DeclarationFault(
                    at, report.Verb,
                    $"measures shares along their order with {ordered.Listed()}, and the answers '{output.Verb}' names are no shares in an order: "
                    + "they are when 'target.distribution' says its columns are, with 'ordered': true.");
            }

            if (report.Metrics.Where(metric => metric.Family() == MetricFamily.Shares).ToArray() is [_, ..] shares && !output.Takes(MetricFamily.Shares))
            {
                yield return new DeclarationFault(
                    at, report.Verb,
                    $"measures shares with {shares.Listed()}, and the answers '{output.Verb}' names are no shares of a whole: "
                    + "name the columns a whole is divided among with 'target.distribution'.");
            }
        }
    }
}
