// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Tensors;
using Onnxify.Safetensors;

namespace DeepSharp.Import.PyTorch;

/// <summary>How PyTorch keeps the numbers of one slot of a network, and what reading its tensor into the slot comes to.</summary>
/// <param name="path">The slot's path in the network.</param>
internal abstract class TorchSlot(string path)
{
    /// <summary>The slot's path in the network.</summary>
    public string Path => path;

    /// <summary>What the file's tensor for the slot comes to: the number to put into the slot, or why it cannot go in.</summary>
    public abstract Reading Read(StoredTensor tensor);

    /// <summary>The slot of a linear layer: its weights in PyTorch's layout, its bias as it is, or the reason the layout is not told.</summary>
    public static TorchSlot Of(Dense dense, NamedSlot named, ChannelOrder? order, string? untold) =>
        !ReferenceEquals(named.Slot, dense.Weight) ? new VectorSlot(named.Path, dense.Outputs, null)
            : untold is null ? new LinearSlot(named.Path, dense, order) : new UntoldSlot(named.Path, untold);

    /// <summary>The slot of a normalisation: a vector of its features, or the reason the order of its features is not told.</summary>
    public static TorchSlot Of(Normalisation norm, NamedSlot named, ChannelOrder? order, string? untold) =>
        untold is null ? new VectorSlot(named.Path, norm.Features, order) : new UntoldSlot(named.Path, untold);

    /// <summary>The slot of a recurrent layer or an attention layer: a matrix of gates' weights, or a vector of its biases.</summary>
    public static TorchSlot OfGates(NamedSlot named) =>
        named.Slot.Value.Shape is { Rank: 2 } kept ? new GatesSlot(named.Path, kept[0], kept[1]) : new VectorSlot(named.Path, named.Slot.Value.Shape[0], null);

    /// <summary>The slot of a convolution: its kernel, a transposed one holding its channels in first as PyTorch does, or its bias.</summary>
    public static TorchSlot Of(Convolution convolution, NamedSlot named) =>
        !ReferenceEquals(named.Slot, convolution.Weight) ? new VectorSlot(named.Path, convolution.OutChannels, null)
            : convolution is TransposedConvolution transposed ? new TransposedKernelSlot(named.Path, transposed) : new KernelSlot(named.Path, convolution);

    /// <summary>The fault of the file's tensor for the slot, placed at its name.</summary>
    protected Reading Refused(StoredTensor tensor, string message) => new(null, new SlotLoadFault(tensor.Name, path, $"'{path}' {message}"));
}

/// <summary>What reading one tensor comes to: the number for its slot, or the fault that keeps it out.</summary>
/// <param name="Entry">The number, with the path of its slot; nothing when it is refused.</param>
/// <param name="Fault">Why it is refused; nothing when it goes in.</param>
internal readonly record struct Reading(SlotEntry? Entry, SlotLoadFault? Fault);

/// <summary>A slot whose numbers PyTorch keeps in a layout of its own, turned into the one the slot keeps.</summary>
internal abstract class TurnedSlot(string path) : TorchSlot(path)
{
    /// <summary>The shape PyTorch keeps the slot's tensor in.</summary>
    protected abstract Shape Kept { get; }

    /// <summary>The shape the slot keeps.</summary>
    protected abstract Shape Slot { get; }

    /// <inheritdoc />
    /// <remarks>Refused when its numbers are not floats, or it is not of the shape PyTorch keeps the slot in.</remarks>
    public sealed override Reading Read(StoredTensor tensor)
    {
        var numbers = tensor.Numbers();

        if (numbers.Singles() is not { } values)
        {
            return Refused(tensor,
                $"holds {numbers.DataType.ToWireName()} numbers, and a slot holds 32-bit floats: F16 and BF16 are widened to them and F64 is narrowed, and no other kind of number is read.");
        }

        if (!numbers.Shape.SequenceEqual(Kept.Axes.ToArray().Select(length => (ulong)length)))
        {
            var written = numbers.Shape.Count == 0 ? "scalar" : string.Join('x', numbers.Shape);

            return Refused(tensor, $"is a {Kept} tensor in PyTorch's layout here, and is written as {written}.");
        }

        return new Reading(new SlotEntry(Path, Tensor.From(Slot, Turned(values)), tensor.Name), null);
    }

    /// <summary>The numbers turned from the layout PyTorch keeps them in to the one the slot keeps.</summary>
    protected abstract float[] Turned(float[] kept);
}

/// <summary>
/// A vector — a bias, a normalisation's scale, shift or running statistics — kept alike, but for the features of a series, an
/// image or a volume a flatten made rows of, which PyTorch orders channel by channel.
/// </summary>
/// <param name="path">The slot's path.</param>
/// <param name="length">How many numbers it holds.</param>
/// <param name="order">The series, image or volume a flatten made its features of; nothing for features as they come.</param>
internal sealed class VectorSlot(string path, int length, ChannelOrder? order) : TurnedSlot(path)
{
    /// <inheritdoc />
    protected override Shape Kept => new(length);

    /// <inheritdoc />
    protected override Shape Slot => new(length);

    /// <inheritdoc />
    protected override float[] Turned(float[] kept) =>
        order is { } image ? [.. Enumerable.Range(0, length).Select(place => kept[image.TorchPlace(place)])] : kept;
}

/// <summary>
/// A recurrent layer's weights: PyTorch keeps them outputs by inputs, the gates one block after another along the outputs, and here they are
/// inputs by outputs, the gates in the same order. The numbers a recurrent layer reads are the steps' channels and its own state, which no
/// flatten orders channel by channel, so they are turned and nothing more.
/// </summary>
/// <param name="path">The slot's path.</param>
/// <param name="inputs">What the weights read: the step's channels, or the state.</param>
/// <param name="outputs">What the weights make: the gates' numbers.</param>
internal sealed class GatesSlot(string path, int inputs, int outputs) : TurnedSlot(path)
{
    /// <inheritdoc />
    protected override Shape Kept => new(outputs, inputs);

    /// <inheritdoc />
    protected override Shape Slot => new(inputs, outputs);

    /// <inheritdoc />
    protected override float[] Turned(float[] kept)
    {
        var turned = new float[kept.Length];

        for (var output = 0; output < outputs; output++)
        {
            for (var input = 0; input < inputs; input++)
            {
                turned[(input * outputs) + output] = kept[(output * inputs) + input];
            }
        }

        return turned;
    }
}

/// <summary>
/// An embedding's vectors: a row for each category, in the order of its places, by the numbers of a vector — PyTorch's
/// <c>Embedding.weight</c> as it is kept, since the row a place looks up is the row the category's one picks here.
/// </summary>
/// <param name="path">The slot's path.</param>
/// <param name="embedding">The layer.</param>
internal sealed class VectorsSlot(string path, Embedding embedding) : TurnedSlot(path)
{
    /// <inheritdoc />
    protected override Shape Kept => embedding.Weight.Value.Shape;

    /// <inheritdoc />
    protected override Shape Slot => embedding.Weight.Value.Shape;

    /// <inheritdoc />
    protected override float[] Turned(float[] kept) => kept;
}

/// <summary>
/// A linear layer's weights: PyTorch keeps them outputs by inputs, and here they are inputs by outputs — each input, when a
/// flatten made the inputs of a series, an image or a volume, found where PyTorch's channel by channel order puts it.
/// </summary>
/// <param name="path">The slot's path.</param>
/// <param name="dense">The layer.</param>
/// <param name="order">The series, image or volume a flatten made its inputs of; nothing for inputs as they come.</param>
internal sealed class LinearSlot(string path, Dense dense, ChannelOrder? order) : TurnedSlot(path)
{
    /// <inheritdoc />
    protected override Shape Kept => new(dense.Outputs, dense.Inputs);

    /// <inheritdoc />
    protected override Shape Slot => new(dense.Inputs, dense.Outputs);

    /// <inheritdoc />
    protected override float[] Turned(float[] kept)
    {
        var (inputs, outputs) = (dense.Inputs, dense.Outputs);
        var turned = new float[kept.Length];

        for (var input = 0; input < inputs; input++)
        {
            var place = order?.TorchPlace(input) ?? input;

            for (var output = 0; output < outputs; output++)
            {
                turned[(input * outputs) + output] = kept[(output * inputs) + place];
            }
        }

        return turned;
    }
}

/// <summary>
/// A convolution's kernel, along one, two or three axes: PyTorch keeps it channels out, channels in, then the window's steps,
/// or rows and columns, or planes, rows and columns; here it is the window's places and then the channels in, by the channels
/// out — the same numbers, nothing flipped.
/// </summary>
/// <param name="path">The slot's path.</param>
/// <param name="convolution">The layer.</param>
internal sealed class KernelSlot(string path, Convolution convolution) : TurnedSlot(path)
{
    /// <inheritdoc />
    /// <remarks>Channels in a group: PyTorch keeps as many channels in as one group holds, and so does this library.</remarks>
    protected override Shape Kept =>
        new([convolution.OutChannels, convolution.InChannels / convolution.Groups, .. convolution.WindowSides()]);

    /// <inheritdoc />
    protected override Shape Slot => convolution.Weight.Value.Shape;

    /// <inheritdoc />
    protected override float[] Turned(float[] kept)
    {
        // The window's places are one run of numbers in both layouts, in the same order: first axis slowest, last axis fastest.
        var outputs = convolution.OutChannels;
        var inputs = convolution.InChannels / convolution.Groups;
        var places = convolution.Weight.Value.Shape[0] / inputs;
        var turned = new float[kept.Length];

        for (var output = 0; output < outputs; output++)
        {
            for (var input = 0; input < inputs; input++)
            {
                for (var place = 0; place < places; place++)
                {
                    turned[(((place * inputs) + input) * outputs) + output] = kept[(((output * inputs) + input) * places) + place];
                }
            }
        }

        return turned;
    }
}

/// <summary>
/// A transposed convolution's kernel: PyTorch keeps it channels in, then the channels out of one group, then the window's
/// places; here it is a row for every channel in, holding the window's places by the channels out of one group — the same
/// numbers, nothing flipped.
/// </summary>
/// <param name="path">The slot's path.</param>
/// <param name="convolution">The layer.</param>
internal sealed class TransposedKernelSlot(string path, TransposedConvolution convolution) : TurnedSlot(path)
{
    /// <inheritdoc />
    protected override Shape Kept =>
        new([convolution.InChannels, convolution.OutChannels / convolution.Groups, .. convolution.WindowSides()]);

    /// <inheritdoc />
    protected override Shape Slot => convolution.Weight.Value.Shape;

    /// <inheritdoc />
    protected override float[] Turned(float[] kept)
    {
        var inputs = convolution.InChannels;
        var outputs = convolution.OutChannels / convolution.Groups;
        var places = convolution.Weight.Value.Shape[1] / outputs;
        var turned = new float[kept.Length];

        for (var input = 0; input < inputs; input++)
        {
            for (var output = 0; output < outputs; output++)
            {
                for (var place = 0; place < places; place++)
                {
                    turned[(((input * places) + place) * outputs) + output] = kept[(((input * outputs) + output) * places) + place];
                }
            }
        }

        return turned;
    }
}

/// <summary>What the reader asks of a convolution that the layers themselves do not say.</summary>
internal static class ConvolutionWindowExtensions
{
    extension(Convolution convolution)
    {
        /// <summary>The sides of its window in the order PyTorch keeps them: the steps; the rows and columns; the planes, rows and columns.</summary>
        public int[] WindowSides()
        {
            if (convolution is Conv1D series)
            {
                return [series.Window.Length];
            }

            if (convolution is Conv2D image)
            {
                return [image.Window.Height, image.Window.Width];
            }

            if (convolution is Conv1DTranspose line)
            {
                return [line.Window.Length];
            }

            if (convolution is Conv2DTranspose plane)
            {
                return [plane.Window.Height, plane.Window.Width];
            }

            if (convolution is Conv3DTranspose block)
            {
                return [block.Window.Depth, block.Window.Height, block.Window.Width];
            }

            // A convolution is along one, two or three axes, and no other kind can be written.
            var volume = ((Conv3D)convolution).Window;

            return [volume.Depth, volume.Height, volume.Width];
        }
    }
}

/// <summary>A slot whose layout in PyTorch is not told: its tensor is refused, saying why.</summary>
/// <param name="path">The slot's path.</param>
/// <param name="why">Why, after the slot's name.</param>
internal sealed class UntoldSlot(string path, string why) : TorchSlot(path)
{
    /// <inheritdoc />
    public override Reading Read(StoredTensor tensor) => Refused(tensor, why);
}

/// <summary>
/// A series, an image or a volume a flatten made a row of: here place by place, each place's channels together; in PyTorch
/// channel by channel, each channel's places together in the order the axes run, the first slowest.
/// </summary>
/// <param name="Places">How many places each channel has: the steps of a series, the rows times the columns of an image, the planes times the rows times the columns of a volume.</param>
/// <param name="Channels">Its channels.</param>
internal readonly record struct ChannelOrder(int Places, int Channels)
{
    /// <summary>Where PyTorch's row keeps the value this row keeps at a place.</summary>
    /// <param name="place">The place in the row here.</param>
    public int TorchPlace(int place) => ((place % Channels) * Places) + (place / Channels);
}
