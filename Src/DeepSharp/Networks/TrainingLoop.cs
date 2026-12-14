// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

public sealed partial class CompiledNetwork
{
    // One run of the loop: the backend, the stream and the parameters it moves, fixed for the run.
    private sealed class Loop(CompiledNetwork compiled, FitOptions options)
    {
        private readonly ITensorBackend _backend = options.Backend;
        private readonly RandomStream _stream = new(options.Seed);
        private readonly Parameter[] _parameters = [.. compiled.Network.Parameters().Where(parameter => parameter.Learns).Distinct()];

        // The parameters the loss adds a penalty for: only those that learn.
        private readonly Parameter[] _penalised = [.. compiled.Network.Parameters().Where(parameter => parameter.Learns && parameter.Rules.Penalises).Distinct()];

        // The average of each parameter the run keeps, when it keeps one: the parameter itself at the first step, and after it
        // the last average moved a share of the way to the parameter.
        private readonly Dictionary<Parameter, Tensor> _averages = [];

        // What every epoch is judged by: the validation loss, unless the run's early stopping watches another number.
        private readonly EpochJudge _judge = options.EarlyStopping?.Watching ?? new ValidationLossJudge();

        // The loss scale of the step in hand, when the run scales its loss: the options' scale, or where a checkpoint left it.
        private LossScaler? _scaler = options.LossScale is { } scale ? new LossScaler(scale, new ScalerState(scale.Initial, 0)) : null;

        // One epoch over the training rows, shuffled afresh for it: its loss, every batch's weighted by the rows it held — the batches
        // whose loss was a number, where the run scales its loss. A step is taken from the mean of the gradients of a window of batches,
        // cut short where the epoch ends.
        internal Trained Train(TrainingData train, int epoch, double rate)
        {
            var order = _stream.Draw("shuffle", epoch, 0).Permutation(train.Count);
            var total = 0d;
            var seen = 0;
            var skipped = 0;
            var lost = false;
            Gradients? window = null;
            var counted = 0;

            for (int start = 0, step = 0; start < order.Length; start += options.BatchSize, step++)
            {
                options.Cancellation.ThrowIfCancellationRequested();

                var batch = train.Rows(order.AsSpan(start, Math.Min(options.BatchSize, order.Length - start)));
                var recording = new RecordingBackend(_backend);
                var outputs = compiled.Network.Forward(batch.Features, Pass.Training(recording, _stream, epoch, step).Recomputing(options.Recompute));
                var loss = Penalised(PartLoss(outputs, batch, recording), recording);
                var value = loss.Values[0];

                if (float.IsFinite(value))
                {
                    var gradients = WorkedBack(recording, loss);

                    window = window is null ? gradients : window.Added(gradients, _backend);
                    total += (double)value * batch.Count;
                    seen += batch.Count;
                }
                else if (_scaler is null)
                {
                    throw new InvalidOperationException(string.Create(
                        CultureInfo.InvariantCulture,
                        $"The loss of batch {step + 1} of epoch {epoch + 1} is {value}, not a finite number: the rows, the rate or the network's start have driven it past what a float holds, and training on it would learn nothing."));
                }
                else
                {
                    // A step whose loss is not a number is lost as one whose gradients are not.
                    lost = true;
                }

                counted++;

                if (counted == options.StepEvery || start + options.BatchSize >= order.Length)
                {
                    if (lost)
                    {
                        _scaler!.Overflowed();
                        skipped++;
                    }
                    else if (!Step(window!.Averaged(counted, _backend), rate))
                    {
                        skipped++;
                    }

                    (window, counted, lost) = (null, 0, false);
                }
            }

            if (seen == 0)
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Every batch of epoch {epoch + 1} has a loss that is not a finite number, so the epoch has no loss to report: the rows, the rate or the network's start have driven it past what the width holds."));
            }

            return new Trained(total / seen, skipped);
        }

        // The gradients of the parameters, worked back from the loss — from the loss scale where the run scales its loss.
        private Gradients WorkedBack(RecordingBackend recording, Tensor loss) =>
            _scaler is { } scaler
                ? recording.GradientsOf(loss, _parameters.Select(parameter => parameter.Value), _backend.Fill(new Shape(), (float)scaler.Scale))
                : recording.GradientsOf(loss, _parameters.Select(parameter => parameter.Value));

        // One step from the gradients of a window: scaled down by the loss scale and held to be numbers, each value clipped first, then
        // their whole norm, then the optimizer's step, then the averages moved on. A step whose gradients are not numbers is skipped:
        // nothing moves, and nothing remembers it, but the scale.
        private bool Step(Gradients gradients, double rate)
        {
            double? squares = null;

            if (_scaler is { } scaler)
            {
                gradients = gradients.Scaled(1d / scaler.Scale, _backend);
                squares = gradients.Squares(_backend);

                if (!double.IsFinite(squares.Value))
                {
                    scaler.Overflowed();

                    return false;
                }
            }

            if (options.ClipValue is { } bound)
            {
                gradients = gradients.Clamped(_parameters, bound, _backend);
                squares = null;
            }

            compiled.Optimizer.Step(_parameters, options.GradientClip?.Clipped(gradients, _backend, squares) ?? gradients, rate, _backend);

            if (options.Average is { } share)
            {
                foreach (var parameter in _parameters.Distinct())
                {
                    _averages[parameter] = _averages.TryGetValue(parameter, out var average) ? _backend.Lerped(average, parameter.Value, 1 - share) : parameter.Value;
                }
            }

            _scaler?.Stepped();

            return true;
        }

        // The network holds its averages in place of its weights once the run is done, the running statistics aside.
        internal void ApplyAverages()
        {
            foreach (var (parameter, average) in _averages)
            {
                parameter.Replace(average);
            }
        }

        // The loss on rows the network is judged by — evaluation passes a batch at a time, each weighted by the rows it held — and
        // the number the run's judge makes of it: both by the averages in the weights' place, while the run judges by them, and
        // the weights put back after.
        internal Judging Evaluate(TrainingData rows, int epoch)
        {
            if (!options.JudgedByAverage || _averages.Count == 0)
            {
                return Judged(rows, epoch);
            }

            var weights = _averages.Keys.ToDictionary(parameter => parameter, parameter => parameter.Value);

            foreach (var (parameter, average) in _averages)
            {
                parameter.Replace(average);
            }

            try
            {
                return Judged(rows, epoch);
            }
            finally
            {
                foreach (var (parameter, value) in weights)
                {
                    parameter.Replace(value);
                }
            }
        }

        // Every slot the network holds, by path, with each parameter's average in its place: running statistics as they are.
        internal IReadOnlyDictionary<string, Tensor> AveragedSlots() =>
            compiled.Network.Slots().ToDictionary(
                named => named.Path,
                named => named.Slot is Parameter parameter && _averages.TryGetValue(parameter, out var average) ? average : named.Slot.Value);

        private Judging Judged(TrainingData rows, int epoch)
        {
            options.Cancellation.ThrowIfCancellationRequested();

            var total = 0d;
            var penalty = _penalised.Length == 0 ? 0f : Penalised(_backend.Fill(new Shape(), 0f), _backend).Values[0];

            for (var start = 0; start < rows.Count; start += options.BatchSize)
            {
                var batch = rows.Slice(start, Math.Min(options.BatchSize, rows.Count - start));
                var outputs = compiled.Network.Forward(batch.Features, Pass.Evaluation(_backend));
                var value = PartLoss(outputs, batch, _backend).Values[0] + penalty;

                if (!float.IsFinite(value))
                {
                    throw new InvalidOperationException(string.Create(
                        CultureInfo.InvariantCulture,
                        $"The validation loss of epoch {epoch + 1} is {value}, not a finite number: the network's outputs on the validation rows have gone past what a float holds, and no epoch can be judged by it."));
                }

                total += (double)value * batch.Count;
            }

            var loss = total / rows.Count;
            var watched = _judge.Judged(compiled, rows, loss, _backend);

            if (!double.IsFinite(watched))
            {
                throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Epoch {epoch + 1} is judged by {_judge.Name}, which said {watched}, not a finite number: no epoch can be judged by it."));
            }

            return new Judging(loss, watched);
        }

        // The loss of a batch, each row by its weight: over the variants of each row, for a network that answers with several.
        private Tensor PartLoss(Tensor outputs, TrainingData batch, ITensorBackend backend) =>
            compiled.Network.Variants is not null
                ? compiled.Loss.OfVariants(outputs, batch, backend)
                : compiled.Loss.Of(outputs, batch, backend);

        // The loss with the penalty of every parameter that learns added to it: what the run reports, and what it is differentiated by.
        private Tensor Penalised(Tensor loss, ITensorBackend backend)
        {
            foreach (var parameter in _penalised)
            {
                loss = backend.Add(loss, parameter.PenaltyOver(backend)!);
            }

            return loss;
        }

        internal IReadOnlyDictionary<string, Tensor> Slots() => compiled.Network.Slots().ToDictionary(named => named.Path, named => named.Slot.Value);

        internal void Restore(IReadOnlyDictionary<string, Tensor> slots)
        {
            foreach (var named in compiled.Network.Slots())
            {
                named.Slot.Replace(slots[named.Path]);
            }
        }

        internal Checkpoint Checkpoint(List<Epoch> epochs, Judgement? judgement)
        {
            var memory = new Dictionary<string, SlotMemory>();

            foreach (var named in compiled.Network.Slots())
            {
                if (named.Slot is Parameter parameter && compiled.Optimizer.KeptOf(parameter) is { } remembered)
                {
                    memory[named.Path] = remembered;
                }
            }

            return new Checkpoint(new Resumable(options.Seed, [.. epochs], Slots(), memory)
            {
                Judgement = judgement,
                Pace = Pace.Of(options),
                Engine = Engine.Of(options.Backend),
                Averaged = options.Average is null ? null : Averaged(),
                Scaler = _scaler?.State,
                Held = [.. compiled.Network.Slots().Where(named => named.Slot is Parameter { Learns: false }).Select(named => named.Path).Order(StringComparer.Ordinal)],
                RateShares = Shared(compiled.Network),
            });
        }

        // The averages the run keeps, by the path of the parameter each belongs to.
        private Dictionary<string, Tensor> Averaged() =>
            compiled.Network.Slots()
                .Where(named => named.Slot is Parameter parameter && _averages.ContainsKey(parameter))
                .ToDictionary(named => named.Path, named => _averages[(Parameter)named.Slot]);

        // Puts the network, the optimizer and the history back where the checkpoint left them — a checkpoint already found to be
        // of this run's seed, batch size, early stopping, clip and engine, as far as it records them, and of this network's slots; the
        // judgement goes on only where this run is judged too.
        internal Judgement? Resume(Resumable state, List<Epoch> epochs, bool watched)
        {
            Restore(state.Slots);

            if (_scaler is not null && state.Scaler is { } scaler)
            {
                _scaler = new LossScaler(options.LossScale!, scaler);
            }

            foreach (var slot in compiled.Network.Slots())
            {
                if (slot.Slot is Parameter parameter && state.Memory.TryGetValue(slot.Path, out var remembered))
                {
                    compiled.Optimizer.PutBack(parameter, remembered);
                }
            }

            if (state.Averaged is { } averaged)
            {
                foreach (var slot in compiled.Network.Slots().Where(each => each.Slot is Parameter && averaged.ContainsKey(each.Path)))
                {
                    _averages[(Parameter)slot.Slot] = averaged[slot.Path];
                }
            }

            epochs.AddRange(state.History);

            return watched ? state.Judgement : null;
        }
    }
}
