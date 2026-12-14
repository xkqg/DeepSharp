// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

public static partial class NetworkWords
{
    extension(PartDeclaration optimizer)
    {
        /// <summary>The optimizer a declared part names.</summary>
        /// <returns>The optimizer.</returns>
        /// <exception cref="NotSupportedException">It gives a name these words do not know.</exception>
        /// <exception cref="ArgumentException">A setting is outside what the optimizer takes, or its options do not go together.</exception>
        public Optimizer Moved()
        {
            var moved = OptimizerVocabulary.Lowered(optimizer)(OptimizerVocabulary.Kind(optimizer.Kind).Completed(optimizer));

            moved.Validate();

            return moved;
        }
    }

    extension(PartDeclaration loss)
    {
        /// <summary>The loss a declared part names.</summary>
        /// <returns>The loss.</returns>
        /// <exception cref="NotSupportedException">It gives a name these words do not know.</exception>
        public Loss Judged() => LossVocabulary.Lowered(loss)(LossVocabulary.Kind(loss.Kind).Completed(loss));
    }

    extension(PartDeclaration schedule)
    {
        /// <summary>How the rate changes from epoch to epoch, as a declared part names it.</summary>
        /// <returns>The schedule.</returns>
        /// <exception cref="NotSupportedException">It gives a name these words do not know.</exception>
        public LearningRateSchedule Scheduled() => ScheduleVocabulary.Lowered(schedule)(schedule);
    }

    extension(PartDeclaration stopping)
    {
        /// <summary>When the run a declared part names stops, or nothing when it goes on to its last pass.</summary>
        /// <returns>The stopping, or nothing.</returns>
        /// <exception cref="NotSupportedException">It gives a name these words do not know.</exception>
        public EarlyStopping? Stops() => StoppingVocabulary.Lowered(stopping)(stopping);
    }
}
