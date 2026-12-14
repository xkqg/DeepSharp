// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Learners;

/// <summary>The preparation of the passengers that the study tests share, after their split.</summary>
internal static class PassengerPreparation
{
    /// <summary>The passenger list read and declared, divided by who survived, prepared with the median age, and its answer named.</summary>
    /// <param name="csv">Where the list is read from.</param>
    /// <returns>The builder, the report still to be declared.</returns>
    internal static FittingBuilder Stratified(string csv) =>
        Pdd.Create()
            .ReadCsv(csv)
            .Declare(schema => schema.Integer("survived", "sibsp", "parch").Category("pclass", "sex").Optional("age", ColumnKind.Number).Number("fare"))
            .SplitStratified("survived", train: 0.70, validation: 0.15)
            .Prepared(With.Median)
            .Target("survived");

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
