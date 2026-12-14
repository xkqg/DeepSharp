// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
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
    private readonly IReadOnlyList<PreparedData> _prepared;
    private readonly Batch[] _validation;
    private readonly EnsembleValidation _together;

    /// <summary>Judges every epoch by a measure of the validation rows a pipeline prepared.</summary>
    /// <param name="metric">The measure: any a report takes that is one number, so neither the confusion matrix nor an interval's coverage or width.</param>
    /// <param name="prepared">The pipeline's rows, whose validation part is measured.</param>
    /// <exception cref="ArgumentNullException"><paramref name="prepared"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The measure is no single number of a model's answers, or none of the measures.</exception>
    public MetricJudge(Metric metric, PreparedData prepared)
        : this(metric, [prepared ?? throw new ArgumentNullException(nameof(prepared))], EnsembleValidation.Alike)
    {
    }

    // Judges the members of a joint fit together, each by its own pipeline's validation rows: their combined answer on the rows
    // every member set aside alike, or each fold's rows answered by the member that held them out.
    internal MetricJudge(Metric metric, IReadOnlyList<PreparedData> prepared, EnsembleValidation together)
    {
        if (metric is Metric.ConfusionMatrix || metric.MeasuresAnInterval() || !Vocabulary<Metric>.Has(metric))
        {
            throw new ArgumentOutOfRangeException(
                nameof(metric), metric, "An epoch is judged by one number of the network's answers: not the confusion matrix, and not an interval's coverage or width, which a run has no interval for.");
        }

        _metric = metric;
        _prepared = prepared;
        _validation = [.. prepared.Select(each => each.Batch(Part.Validation, TrainedNetwork.FeatureNeeds))];
        _together = together;
    }

    /// <inheritdoc />
    public override string Name => _metric.Word();

    /// <inheritdoc />
    public override BetterWhen Direction => _metric.RisesWhenBetter() ? BetterWhen.Higher : BetterWhen.Lower;

    /// <inheritdoc />
    public override double Judged(CompiledNetwork network, TrainingData rows, double loss, ITensorBackend backend)
    {
        ArgumentNullException.ThrowIfNull(network);

        return Measurement.Of(_prepared[0], _metric, Answered(network, 0, backend));
    }

    /// <inheritdoc />
    /// <remarks>
    /// A judge made for one pipeline measures its validation rows alone, so it judges one member: the rows another member set aside
    /// may be rows the first learned from.
    /// </remarks>
    /// <exception cref="ArgumentException">There is not one member for each pipeline this judge was made for.</exception>
    public override double Judged(IReadOnlyList<JudgedMember> members)
    {
        ArgumentNullException.ThrowIfNull(members);

        if (members.Count != _prepared.Count)
        {
            throw new ArgumentException(
                string.Create(CultureInfo.InvariantCulture, $"This judge measures the validation rows of {_prepared.Count} pipeline(s), one for each member, and {members.Count} members are judged: a member is never judged on rows another set aside, which it may have learned from."),
                nameof(members));
        }

        return Measurement.Of([.. members.Select((member, at) => new MemberPredictions(_prepared[at], [Answered(member.Network, at, member.Backend)]))], _metric, _together);
    }

    // What a network answers for the validation rows of the pipeline at a place, as the report measures them.
    private PartPredictions Answered(CompiledNetwork network, int at, ITensorBackend backend) =>
        new(
            _validation[at],
            TrainedNetwork.Answered(network.Network, network.Loss, _validation[at].Features, new Chunking(backend, TrainedNetwork.ServingBatchSize) { Example = _validation[at].ExampleShape }));
}
