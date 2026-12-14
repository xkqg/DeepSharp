// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Learners;

/// <summary>The preparation of the passengers that the study tests share, after their split.</summary>
internal static class PassengerPreparation
{
    extension(FittingBuilder split)
    {
        /// <summary>The age filled, every category one-hot, and age, fare, sibsp and parch scaled onto minus one to one.</summary>
        /// <param name="fill">How the age is filled.</param>
        /// <returns>The builder, the answer still to be named.</returns>
        internal FittingBuilder Prepared(FillStrategy fill) =>
            split.FillMissing("age", fill)
                .EncodeCategories()
                .Normalise("age", Scale.MidRange)
                .Normalise("fare", Scale.MidRange)
                .Normalise("sibsp", Scale.MidRange)
                .Normalise("parch", Scale.MidRange);
    }
}
