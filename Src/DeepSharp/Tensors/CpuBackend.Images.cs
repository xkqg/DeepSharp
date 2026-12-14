// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Tensors;

public sealed partial class CpuBackend
{
    /// <inheritdoc />
    public Tensor Unfold(Tensor images, Window window)
    {
        images.RequireImagesFor(window);

        var walk = new ImageWalk(images.Shape, window);
        var source = images.Values;
        var result = new float[walk.Patches.Count];

        foreach (var cell in walk.Cells())
        {
            source.Slice(cell.Image, walk.Channels).CopyTo(result.AsSpan(cell.Patch, walk.Channels));
        }

        return Tensor.Wrap(walk.Patches, result);
    }

    /// <inheritdoc />
    /// <remarks>What lands on one place is added up in double precision, like every total here.</remarks>
    public Tensor Fold(Tensor patches, Shape images, Window window)
    {
        patches.RequirePatchesOf(images, window);

        var walk = new ImageWalk(images, window);
        var source = patches.Values;
        var totals = new double[images.Count];

        foreach (var cell in walk.Cells())
        {
            for (var channel = 0; channel < walk.Channels; channel++)
            {
                totals[cell.Image + channel] += source[cell.Patch + channel];
            }
        }

        return Tensor.Wrap(images, [.. totals.Select(total => (float)total)]);
    }

    /// <summary>
    /// A window's walk over a batch of images, channels last: every place it stands, and every place of the image each of
    /// its cells covers there — which is what unfolding copies out and folding adds back. It starts where the window's
    /// border, as <see cref="Window.BordersOver"/> works it out, puts its first patch.
    /// </summary>
    private sealed class ImageWalk(Shape images, Window window)
    {
        private readonly int _count = images[0];
        private readonly int _height = images[1];
        private readonly int _width = images[2];
        private readonly int _rows = window.RowsOver(images[1]);
        private readonly int _columns = window.ColumnsOver(images[2]);
        private readonly Placing _placing = window.PlacingOver(images[1], images[2]);

        /// <summary>How many values each place of an image holds.</summary>
        public int Channels { get; } = images[3];

        /// <summary>The patches' shape: a row for every image and every place the window stands, each as long as the window holds.</summary>
        public Shape Patches { get; } = window.PatchesOver(images);

        /// <summary>
        /// Every cell of every patch that covers the image rather than its border: where its channels start in the patches,
        /// and where they start in the images.
        /// </summary>
        public IEnumerable<CoveredCell> Cells()
        {
            var patch = 0;

            for (var image = 0; image < _count; image++)
            {
                for (var row = 0; row < _rows; row++)
                {
                    for (var column = 0; column < _columns; column++)
                    {
                        for (var down = 0; down < window.Height; down++)
                        {
                            for (var across = 0; across < window.Width; across++)
                            {
                                var y = (row * _placing.Stride.Down) - _placing.Border.Top + (down * _placing.Dilation.Down);
                                var x = (column * _placing.Stride.Across) - _placing.Border.Left + (across * _placing.Dilation.Across);

                                if (y >= 0 && y < _height && x >= 0 && x < _width)
                                {
                                    yield return new CoveredCell(patch, ((((image * _height) + y) * _width) + x) * Channels);
                                }

                                patch += Channels;
                            }
                        }
                    }
                }
            }
        }
    }

    /// <summary>Where a cell's channels start in the patches, and where the same values start in the images.</summary>
    private readonly record struct CoveredCell(int Patch, int Image);
}
