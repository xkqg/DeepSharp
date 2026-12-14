// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>The seeds a declaration takes when it names none.</summary>
public static class DeclaredSeeds
{
    /// <summary>The number the random draws of a run are worked out from, so the same declaration gives the same run.</summary>
    public const int Run = 20260929;

    /// <summary>The number a split deals the rows by, so the same declaration deals the same rows the same way.</summary>
    internal const int Deal = 20260923;
}
