// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Tensors;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace DeepSharp.Learners.MLNet;

/// <summary>
/// One row as ML.NET takes it: the features as one vector, and the answer beside them.
/// </summary>
/// <remarks>
/// The features are <see langword="float" /> because every ML.NET trainer refuses a vector of doubles by name, and
/// because the network path narrows in exactly the same place — so both learners see the same numbers and a comparison
/// between them is a comparison of the learners rather than of two precisions.
/// </remarks>
internal sealed class HandedRow
{
    /// <summary>The features of one row, as the rows name them.</summary>
    public float[] Features { get; init; } = [];

    /// <summary>The answer the row is labelled with, where the answer is a number.</summary>
    public float Label { get; init; }

    /// <summary>The answer the row is labelled with, where the answer is one of two classes.</summary>
    /// <remarks>ML.NET's binary trainers take a boolean and refuse a number, so a nought-or-one answer is handed over as one.</remarks>
    public bool Class { get; init; }

    /// <summary>How much the row counts in what is trained: one, unless the rows say otherwise.</summary>
    public float Weight { get; init; } = 1f;
}

/// <summary>
/// The rows a <see cref="TrainingData"/> holds, as a view ML.NET can read.
/// </summary>
/// <remarks>
/// The one conversion both doors share: a pipeline's rows and a caller's own are both, by the time they reach here, a
/// <see cref="TrainingData"/> — a matrix of features and, for training, a matrix of answers one column wide. The order
/// is the handover's order and nothing may change it: a view that let a trainer shuffle would put the row order outside
/// the declaration, and two runs of one declaration could then differ.
/// </remarks>
internal static class HandedRows
{
    /// <summary>The name the features are handed over under.</summary>
    public const string FeaturesColumn = "Features";

    /// <summary>The name the answer is handed over under.</summary>
    public const string LabelColumn = "Label";

    /// <summary>The name how much each row counts is handed over under.</summary>
    public const string WeightColumn = nameof(HandedRow.Weight);

    /// <summary>A view of rows a prediction is asked of, as ML.NET reads them: every answer handed over as nought.</summary>
    /// <param name="context">The context the view belongs to.</param>
    /// <param name="features">The features, a row for each example.</param>
    /// <param name="classes">Whether the answer is one of two classes rather than a number.</param>
    /// <returns>The view.</returns>
    public static IDataView Of(MLContext context, Tensor features, bool classes) => Viewed(context, features, classes, null);

    /// <summary>A view of rows to train on, as ML.NET reads them: each row's answer, and how much it counts.</summary>
    /// <param name="context">The context the view belongs to.</param>
    /// <param name="rows">The rows: their features, the answer of each, one column wide, and the weight of each when they have one.</param>
    /// <param name="classes">Whether the answer is one of two classes rather than a number.</param>
    /// <returns>The view.</returns>
    public static IDataView Of(MLContext context, TrainingData rows, bool classes) => Viewed(context, rows.Features, classes, rows);

    private static IDataView Viewed(MLContext context, Tensor features, bool classes, TrainingData? answered)
    {
        var width = features.Shape.Count / features.Shape[0];
        var rows = features.Shape[0];
        var values = features.Values.ToArray();
        var labels = answered?.Answers.Values.ToArray();
        var weights = answered?.Weights;

        var definition = SchemaDefinition.Create(typeof(HandedRow));

        definition[nameof(HandedRow.Features)].ColumnName = FeaturesColumn;
        definition[nameof(HandedRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, width);
        definition[classes ? nameof(HandedRow.Class) : nameof(HandedRow.Label)].ColumnName = LabelColumn;

        return context.Data.LoadFromEnumerable(
            Enumerable.Range(0, rows).Select(row => new HandedRow
            {
                Features = values[(row * width)..((row * width) + width)],
                Label = labels is null ? 0f : labels[row],
                Class = labels is not null && labels[row] is not 0f,
                Weight = weights is null ? 1f : (float)weights[row],
            }),
            definition);
    }
}
