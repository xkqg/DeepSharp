// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Networks;

namespace DeepSharp.Import.Onnx;

internal sealed partial class OnnxGraph
{
    // A Split or a Slice of a row's columns: each column block it gives is a step of its own, taking the value cut.
    private void Cut(OnnxNode node, List<string> data)
    {
        if (data.Count != 1)
        {
            node.Refuse(Several(node, data));

            return;
        }

        var made = _values[data[0]];
        var axis = node.Operator == OnnxOps.Split ? node.Whole("axis", 0) : Axis(node);

        if (!IsLastAxis(made.Reaching, axis) || made.Reaching.Lifted || Stepwise(made.Reaching.Flow))
        {
            node.Refuse(string.Create(
                CultureInfo.InvariantCulture,
                $"it cuts axis {axis}, and a network here cuts columns out of what it is handed: the last axis, a row's second or an image's channels."));

            return;
        }

        if (node.Operator == OnnxOps.Slice)
        {
            Sliced(node, made);

            return;
        }

        if (Sizes(node, made) is not { } sizes)
        {
            return;
        }

        var first = 0;

        for (var at = 0; at < sizes.Length; at++)
        {
            if (node.Taken(at) is { } name)
            {
                Columned(node, name, made, new Run(first, sizes[at]));
            }

            first += sizes[at];
        }
    }

    // The lengths a Split cuts into: the ones it states, as an input from ONNX 13 or an attribute before, or equal parts.
    private int[]? Sizes(OnnxNode node, Made made)
    {
        var count = node.Outputs.Count;
        int[] sizes;

        if (node.Input(1).Length > 0)
        {
            var held = _numbers.Wholes(node.Input(1));

            if (held.Values is not { } values || !values.All(OnnxNode.IsLength))
            {
                node.Refuse($"its sizes, '{node.Input(1).Quoted()}', {held.Fault ?? "are lengths of one column or more."}");

                return null;
            }

            sizes = [.. values.Select(value => (int)value)];
        }
        else if (node.Says("split"))
        {
            sizes = node.Wholes("split", []);
        }
        else if (made.Width is { } width && count > 0 && width % count == 0)
        {
            sizes = [.. Enumerable.Repeat(width / count, count)];
        }
        else
        {
            node.Refuse("it cuts into equal parts, and a network here needs the width of what it cuts to be stated by the graph's input or a dense layer before it, and to divide by the number of parts.");

            return null;
        }

        if (sizes.Length != count || sizes.Any(size => size < 1) || (made.Width is { } known && sizes.Sum() != known))
        {
            node.Refuse(string.Create(
                CultureInfo.InvariantCulture,
                $"it cuts into [{string.Join(", ", sizes)}], and that is not {count} lengths of one column or more that make up what it cuts."));

            return null;
        }

        return sizes;
    }

    // A Slice of one run of columns: its start and end as the graph states them, an end past the last column the width of the value.
    private void Sliced(OnnxNode node, Made made)
    {
        var starts = Stated(node, 1, "starts");
        var ends = Stated(node, 2, "ends");
        var steps = Stated(node, 4, "steps");

        if (starts is not [var start] || ends is not [var end])
        {
            node.Refuse("it cuts one run of columns, and a network here reads a Slice that states one start and one end.");

            return;
        }

        if (steps is { Length: > 0 } && steps is not [1])
        {
            node.Refuse($"it steps over some columns, by [{string.Join(", ", steps)}], and a network here takes whole runs of columns.");

            return;
        }

        var width = made.Width;
        var from = start < 0 && width is { } known ? start + known : start;
        var to = end < 0 && width is { } wide ? end + wide : end;

        if (to >= int.MaxValue && width is { } whole)
        {
            to = whole;
        }

        if (from < 0 || to is < 0 or >= int.MaxValue)
        {
            node.Refuse("it cuts from or to a column counted from the end, or to the end of the row, and the width of what it cuts is not stated by the graph's input or a dense layer before it.");

            return;
        }

        to = Math.Min(to, width ?? to);

        if (to <= from)
        {
            node.Refuse(string.Create(CultureInfo.InvariantCulture, $"it cuts columns {from} to {to}, and that is no column."));

            return;
        }

        Columned(node, node.Output, made, new Run((int)from, (int)(to - from)));
    }

    // One block of columns as a step of its own.
    private void Columned(OnnxNode node, string output, Made made, Run run)
    {
        _built.Add(new Built(node, new OnnxLayer(description => description.Columns(run.First, run.Count), made.Reaching.Flow), false) { Sources = [made.Step] });
        _values[output] = new Made(_built.Count - 1, made.Reaching, false, run.Count);
    }

    // What a Slice states at a place among its inputs, from ONNX 10, or as an attribute before; none when it states none.
    private long[]? Stated(OnnxNode node, int at, string attribute)
    {
        if (node.Input(at).Length == 0)
        {
            return at < 4 ? [.. node.Wholes(attribute, []).Select(value => (long)value)] : null;
        }

        var held = _numbers.Wholes(node.Input(at));

        if (held.Values is null)
        {
            node.Refuse($"its '{attribute}', '{node.Input(at).Quoted()}', {held.Fault}");
        }

        return held.Values;
    }

    // The one axis a Slice cuts: the first of its axes, where the batch's, nought, is what a Slice leaves out.
    private int Axis(OnnxNode node) => Stated(node, 3, "axes") is [var axis] && OnnxNode.IsInt(axis) ? (int)axis : 0;

    // Whether an ONNX axis is the one that is last here: a row's second, an image's channels, an image with its channels last's last.
    private static bool IsLastAxis(Reaching reaching, int axis)
    {
        var rank = reaching.Flow is Flow.Rows or Flow.FlattenedImages ? 2 : 2 + reaching.Axes;
        var at = axis < 0 ? axis + rank : axis;

        return reaching.Flow == Flow.Images ? at == 1 : at == rank - 1;
    }
}
