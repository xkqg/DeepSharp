// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;
using DeepSharp.Tensors;

namespace DeepSharp.Learners.Networks;

/// <summary>
/// Judges every epoch by a measure a report takes — R², accuracy, an error — of the network's answers on the validation rows a
/// pipeline prepared, in the answer's own units, exactly as the report would take it of the network as it stands: the number
/// early stopping waits on and the best epoch is chosen by, better higher or lower as the measure is.
/// </summary>
/// <remarks>
/// It only chooses an epoch: the validation rows are answered and measured, never learned from, so a run that watches a measure
/// trains the same numbers as one that watches its validation loss.
/// </remarks>
public sealed class MetricJudge : EpochJudge
{
    private readonly Metric _metric;
    private readonly PreparedData _prepared;
    private readonly Batch _validation;

    /// <summary>Judges every epoch by a measure of the validation rows a pipeline prepared.</summary>
    /// <param name="metric">The measure: any a report takes that is one number, so neither the confusion matrix nor an interval's coverage or width.</param>
    /// <param name="prepared">The pipeline's rows, whose validation part is measured.</param>
    /// <exception cref="ArgumentNullException"><paramref name="prepared"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The measure is no single number of a model's answers, or none of the measures.</exception>
    public MetricJudge(Metric metric, PreparedData prepared)
    {
        ArgumentNullException.ThrowIfNull(prepared);

        if (metric is Metric.ConfusionMatrix || metric.MeasuresAnInterval() || !Vocabulary<Metric>.Has(metric))
        {
            throw new ArgumentOutOfRangeException(
                nameof(metric), metric, "An epoch is judged by one number of the network's answers: not the confusion matrix, and not an interval's coverage or width, which a run has no interval for.");
        }

        _metric = metric;
        _prepared = prepared;
        _validation = prepared.Batch(Part.Validation, TrainedNetwork.FeatureNeeds);
    }

    /// <inheritdoc />
    public override string Name => _metric.Word();

    /// <inheritdoc />
    public override BetterWhen Direction => _metric.RisesWhenBetter() ? BetterWhen.Higher : BetterWhen.Lower;

    /// <inheritdoc />
    public override double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend)
    {
        ArgumentNullException.ThrowIfNull(network);

        var answered = TrainedNetwork.Answered(
            network.Network, network.Loss, _validation.Features, new Chunking(backend, TrainedNetwork.ServingBatchSize) { Example = _validation.ExampleShape });

        return Measurement.Of(_prepared, _metric, new PartPredictions(_validation, answered));
    }
}
