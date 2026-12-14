// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Networks;

namespace DeepSharp.Import.Onnx;

internal sealed partial class OnnxGraph
{
    // Writes each layer read without a fault in its words, noting the place each stands at in the stack the description
    // lowers onto; the last, when the loss applies it itself, is left to the loss. A step that takes other than the step before
    // it says which, by the places the steps it takes stand at.
    private List<Placed> Written(List<Built> built)
    {
        var placed = new List<Placed>();
        var places = new Dictionary<int, int>();
        var lifted = built is [.., { Faulted: false, Layer.Owned: { } owned }] && owned == _loss.Activation;
        var before = TheInput;

        for (var at = 0; at < built.Count; at++)
        {
            var (node, layer, faulted) = built[at];
            var sources = built[at].Sources;

            if (faulted || (lifted && at == built.Count - 1))
            {
                continue;
            }

            // A MatMul no Add comes after is a dense layer that adds no bias.
            if (layer.Unbiased is not null && layer.Bare is { } bare)
            {
                layer = layer with { Words = bare, Unbiased = null };
            }

            try
            {
                // A step whose source was refused takes the step written last: the fault is noted where the source is.
                var taking = sources.Select(source => source == TheInput || (!places.ContainsKey(source) && placed.Count == 0)
                    ? Step.Input
                    : (places.TryGetValue(source, out var place) ? place : placed.Count - 1).ToString(CultureInfo.InvariantCulture)).ToArray();

                switch (layer.Join)
                {
                    case Joining.Add:
                        _description.Add(taking);
                        break;
                    case Joining.Multiply:
                        _description.Multiply(taking);
                        break;
                    case Joining.Concatenate:
                        _description.Concatenate(taking);
                        break;
                    default:
                        layer.Words!(_description);

                        if (sources is not [var only] || only != before)
                        {
                            _description.Takes(taking);
                        }

                        break;
                }

                places[at] = placed.Count;
                placed.Add(new Placed(placed.Count, node, layer));
                before = at;
            }
            catch (ArgumentException refused)
            {
                node.Refuse(refused.Message.ReplaceLineEndings(" "));
            }
        }

        if (placed.Count == 0)
        {
            _faults.Add($"{_where}: it holds no layer a network here is built of.");
        }

        return placed;
    }
}
