// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class PipelineBuilder
{
    /// <summary>Holds a share of the rows back, to predict on once a model has been trained.</summary>
    /// <param name="share">How much to hold back, as a fraction or as a percentage.</param>
    /// <returns>This builder, so the split can be written after it.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The share is not a share.</exception>
    /// <exception cref="InvalidOperationException">A share has already been held back, or this builder has been split.</exception>
    /// <remarks>
    /// A fourth part, outside the three a model is trained and measured with: <c>Predict(10)</c> keeps a
    /// tenth of the rows out of everything, and training, validation and test are then the ninety that
    /// remain. Nothing is fitted on it and nothing is measured on it — it is there to be run through the
    /// trained network, the way the data that arrives tomorrow will be.
    /// </remarks>
    public PipelineBuilder Predict(double share)
    {
        ThrowIfSplit();

        _held = _held.Predicting(share);

        return this;
    }

    /// <summary>Sets a share of the rows aside to calibrate an interval on.</summary>
    /// <param name="share">How much to set aside, as a fraction or as a percentage.</param>
    /// <returns>This builder, so the split can be written after it.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The share is not a share.</exception>
    /// <exception cref="InvalidOperationException">A share has already been set aside, or this builder has been split.</exception>
    /// <remarks>
    /// A part of its own, beside training, validation and test: nothing is fitted on these rows and nothing is chosen by them, so
    /// the errors a model makes on them are the errors it will make on rows it has not seen. <c>Calibrate(10)</c> sets a tenth of
    /// the rows aside; what is left is divided as the split says.
    /// </remarks>
    public PipelineBuilder Calibrate(double share)
    {
        ThrowIfSplit();

        _held = _held.Calibrating(share);

        return this;
    }
}
