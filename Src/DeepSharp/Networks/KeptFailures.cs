// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Runtime.ExceptionServices;

namespace DeepSharp.Networks;

/// <summary>Work whose failure is kept, to be thrown where its turn comes.</summary>
internal static class KeptFailures
{
    extension(Action work)
    {
        /// <summary>Runs the work on this thread and keeps what it threw; nothing when it ended well.</summary>
        internal ExceptionDispatchInfo? Failure()
        {
            var ran = new Task(work);

            ran.RunSynchronously(TaskScheduler.Default);

            return ran.Exception is { } failed ? ExceptionDispatchInfo.Capture(failed.InnerException!) : null;
        }
    }
}
