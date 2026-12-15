// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Tensors;
using DeepSharp.Networks;

namespace DeepSharp.Import.Keras;

/// <summary>Keras's <c>Dense</c>: a dense layer, its kernel inputs by outputs as the slot keeps it.</summary>
internal sealed class DenseKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "Dense";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        var units = layer.Setting<int>("units");
        var bias = KeepsBias(layer);
        var pair = layer.Says("lora_rank") ? PairOf(layer) : null;
        var start = Starting(bias) with { LowRank = pair };
        var rules = new Rules(Governing(layer, "kernel", 2, [0]), bias ? Governing(layer, "bias", 1, [0]) : default, Held(layer));

        // Keras saves a layer with a pair as the archive and as the HDF5 file it saved before, and they hold it differently: the
        // file holds the kernel, the bias and both matrices, each as it is; the archive holds the kernel merged with the pair's
        // product and neither matrix, so the layer begins its pair afresh.
        KerasSlot[] slots = pair is null ? WithBias("weight", bias) : [.. WithBias("weight", bias), "lora_a", "lora_b"];

        return new KerasLayer(description => rules.Put(description.Dense(units, start)), ActivationOf(layer))
        {
            Slots = slots,
            Fresh = pair is null ? [] : ["lora_a", "lora_b"],
            Called = pair is null
                ? new Dictionary<string, KerasSlot>()
                : new Dictionary<string, KerasSlot> { ["kernel"] = "weight", ["bias"] = "bias", ["lora_kernel_a"] = "lora_a", ["lora_kernel_b"] = "lora_b" },
        };
    }

    // The pair a Dense layer was given with enable_lora: its rank, and its alpha, which is the rank where Keras leaves it out.
    private static LowRank? PairOf(KerasSettings layer)
    {
        var rank = layer.Setting<int>("lora_rank");
        var alpha = layer.Setting("lora_alpha", (double)rank);

        if (rank < 1 || !double.IsFinite(alpha) || alpha <= 0)
        {
            layer.Refuse($"its low-rank pair is of rank {rank} and alpha {alpha}, and a pair here is of a rank from one and an alpha above nothing.");

            return null;
        }

        return new LowRank(rank, alpha);
    }
}

/// <summary>
/// Keras's <c>BatchNormalization</c>, in Keras's meaning: its momentum the share of the running statistics a batch leaves
/// as they were, and its epsilon.
/// </summary>
internal sealed class BatchNormalizationKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "BatchNormalization";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        RequireLastAxis(layer);

        var momentum = layer.Setting<double>("momentum");
        var epsilon = layer.Setting<double>("epsilon");
        var keeping = Keeping(layer);
        var rules = new Rules(Governing(layer, "gamma", 1, [0]), Governing(layer, "beta", 1, [0]), Held(layer));

        // Keras keeps the scale, then the shift, then the running statistics: the ones it leaves out are not in the file.
        return new KerasLayer(description => rules.Put(description.BatchNorm(momentum, epsilon, keeping)), "linear")
        {
            Slots = [.. Kept(keeping), "running_mean", "running_var"],
        };
    }
}

/// <summary>Keras's <c>LayerNormalization</c>, with its epsilon.</summary>
internal sealed class LayerNormalizationKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "LayerNormalization";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        RequireLastAxis(layer);

        if (layer.Setting("rms_scaling", false))
        {
            layer.Refuse(
                "it scales by rms_scaling, which Keras works out from the variance of the values rather than the root of the mean of their squares, "
                + "and deprecates: a normalisation by the root mean square is Keras's RMSNormalization, which is read.");
        }

        var epsilon = layer.Setting<double>("epsilon");

        var keeping = Keeping(layer);
        var rules = new Rules(Governing(layer, "gamma", 1, [0]), Governing(layer, "beta", 1, [0]), Held(layer));

        return new KerasLayer(description => rules.Put(description.LayerNorm(epsilon, keeping)), "linear") { Slots = [.. Kept(keeping)] };
    }
}

/// <summary>Keras's <c>Dropout</c>, leaving out each value on its own.</summary>
internal sealed class DropoutKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "Dropout";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        var rate = layer.Setting<double>("rate");

        if (layer.Written("noise_shape") is { } noise)
        {
            layer.Refuse($"it leaves values out by a noise shape, {noise.Quoted()}, and a dropout here leaves out each value on its own.");
        }

        return new KerasLayer(description => description.Dropout(rate), "linear");
    }
}

/// <summary>Keras's <c>Flatten</c>, of images laid out with their channels last.</summary>
internal sealed class FlattenKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "Flatten";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        RequireChannelsLast(layer);

        return new KerasLayer(description => description.Flatten(), "linear");
    }
}

/// <summary>Keras's <c>Reshape</c>, stating every length.</summary>
internal sealed class ReshapeKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "Reshape";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        var target = layer.Setting<int[]?>("target_shape");

        if (target is not null && target.Contains(-1))
        {
            layer.Refuse($"its target shape, {layer.Written("target_shape")!.Quoted()}, leaves a length to be worked out, and a reshape here states every length.");
        }

        return new KerasLayer(description => description.Reshape(new Shape(target!)), "linear");
    }
}

/// <summary>Keras's <c>Activation</c>: an activation alone.</summary>
internal sealed class ActivationKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "Activation";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer) => new(null, layer.Setting<string>("activation"));
}

/// <summary>Keras's <c>ReLU</c>, the plain one: no cap, no slope below nothing, no threshold.</summary>
internal sealed class ReluKind : KerasKind
{
    /// <inheritdoc />
    public override string Name => "ReLU";

    /// <inheritdoc />
    public override KerasLayer Read(KerasSettings layer)
    {
        if (layer.Says("max_value") || layer.Setting("negative_slope", 0.0) is not 0.0 || layer.Setting("threshold", 0.0) is not 0.0)
        {
            layer.Refuse(
                "it caps its values, lets some below nothing through or starts above nothing, and a relu here keeps each value above nothing as it is and makes the rest nothing.");
        }

        return new KerasLayer(null, "relu");
    }
}
