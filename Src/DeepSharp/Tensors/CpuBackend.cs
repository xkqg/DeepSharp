// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Numerics.Tensors;
using System.Reflection;
using DeepSharp.Networks;

namespace DeepSharp.Tensors;

/// <summary>
/// The backend that ships: this machine's own vector registers, through .NET's tensor primitives.
/// </summary>
/// <remarks>
/// There is no native library behind this and nothing to install. That is the whole point — a model built
/// here runs inside an ordinary .NET application, on any operating system the runtime reaches, without a
/// hundred megabytes of platform-specific binaries travelling with it.
/// <para>
/// The tensor primitives hold no matrix product, so that one is written here. Every total — a product's inner sum, a
/// column's sum, a mean — is kept in double precision while it is added up: a single-precision total stops taking small
/// values in once it is large, and ten million tenths came to a mean of 0.1087937 rather than a tenth.
/// </para>
/// </remarks>
public sealed partial class CpuBackend : INamesItsVersionAndDevice, IMultipliesTurnedLeft, IMultipliesInBlocks, IStepsAdam
{
    // The version the release is handed, as its package names it: what the assembly says of itself, less the commit Source
    // Link adds after a '+', so every build of one release names the same one.
    private static readonly string Release =
        typeof(CpuBackend).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion.Split('+')[0];

    private int _threads = 1;
    private long _spreadFrom = 1L << 24;

    /// <summary>The light engine a run takes when none is named: a fresh one, which needs nothing installed.</summary>
    public static CpuBackend Light() => new();

    /// <summary>
    /// How many threads of the process a single product may be spread over: one, unless said, which starts none. A host that runs one
    /// training at a time on a machine of many processors may say more; a host that runs several at once has threads enough already.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">It is below one.</exception>
    /// <remarks>
    /// Only a product of 2^24 multiply-adds or more is spread, since below that the threads cost more than they save. The arithmetic
    /// is unchanged whatever the number: a row is added up by one thread, so every product is the very bits it is on one.
    /// </remarks>
    public int Threads
    {
        get => _threads;
        init
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);

            _threads = value;
        }
    }

    /// <summary>How many multiply-adds make a product big enough to be spread over <see cref="Threads"/>.</summary>
    internal long SpreadFrom
    {
        get => _spreadFrom;
        init
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1L);

            _spreadFrom = value;
        }
    }

    /// <inheritdoc />
    public string Name => "cpu";

    /// <inheritdoc />
    /// <remarks>DeepSharp's own version: the arithmetic is DeepSharp's code, so another release of it may round otherwise.</remarks>
    public string Version => Release;

    /// <inheritdoc />
    /// <remarks>This machine's processor.</remarks>
    public string Device => "cpu";

    /// <inheritdoc />
    public Tensor Add(Tensor left, Tensor right) => Elementwise(left, right, TensorPrimitives.Add, nameof(Add));

    /// <inheritdoc />
    public Tensor Subtract(Tensor left, Tensor right) =>
        Elementwise(left, right, TensorPrimitives.Subtract, nameof(Subtract));

    /// <inheritdoc />
    public Tensor Multiply(Tensor left, Tensor right) =>
        Elementwise(left, right, TensorPrimitives.Multiply, nameof(Multiply));

    /// <inheritdoc />
    public Tensor MatMul(Tensor left, Tensor right)
    {
        left.RequireMatrixProduct(right);

        var shape = new ProductShape(left.Shape[0], left.Shape[1], right.Shape[1]);

        return Tensor.Wrap(new Shape(shape.Rows, shape.Columns), Product(left, right, shape, turnedLeft: false));
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentException">Either is not a matrix, or the two have not as many rows as each other.</exception>
    Tensor IMultipliesTurnedLeft.MatMulTurnedLeft(Tensor left, Tensor right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        if (left.Shape.Rank != 2 || right.Shape.Rank != 2 || left.Shape[0] != right.Shape[0])
        {
            throw new ArgumentException($"A matrix turned on its side is multiplied by one with as many rows, and these are {left.Shape} and {right.Shape}.", nameof(right));
        }

        var shape = new ProductShape(left.Shape[1], left.Shape[0], right.Shape[1]);

        return Tensor.Wrap(new Shape(shape.Rows, shape.Columns), Product(left, right, shape, turnedLeft: true));
    }

    /// <inheritdoc />
    /// <remarks>Every block is multiplied by the product <see cref="MatMul"/> is, from its own copy of the numbers, so a block comes to the very bits it is as a matrix alone.</remarks>
    Tensor IMultipliesInBlocks.MatMulInBlocks(Tensor left, Tensor right, BlockProduct how)
    {
        var sizes = left.RequireBlockProduct(right, how);
        var shape = new ProductShape(sizes.Rows, sizes.Inner, sizes.Columns);
        var made = new float[how.Count * sizes.Rows * sizes.Columns];

        for (var block = 0; block < how.Count; block++)
        {
            var first = Block(left, sizes.Left, block, how.TurnLeft);
            var second = Block(right, sizes.Right, block, how.TurnRight);

            Product(first, second, shape, turnedLeft: false).CopyTo(made, block * sizes.Rows * sizes.Columns);
        }

        return Tensor.Wrap(new Shape(how.Count * sizes.Rows, sizes.Columns), made);
    }

    // One block of a stacked matrix, as a matrix of its own and turned on its side where it is to be.
    private static Tensor Block(Tensor stack, BlockShape block, int at, bool turned)
    {
        var numbers = stack.Numbers;
        var from = at * block.Rows * block.Columns;
        var copy = new float[block.Rows * block.Columns];

        if (!turned)
        {
            Array.Copy(numbers, from, copy, 0, copy.Length);

            return Tensor.Wrap(new Shape(block.Rows, block.Columns), copy);
        }

        for (var row = 0; row < block.Rows; row++)
        {
            for (var column = 0; column < block.Columns; column++)
            {
                copy[(column * block.Rows) + row] = numbers[from + (row * block.Columns) + column];
            }
        }

        return Tensor.Wrap(new Shape(block.Columns, block.Rows), copy);
    }

    // The rows of a product, by the one thread that asked or, for a product big enough and an engine told it may, by several.
    private float[] Product(Tensor left, Tensor right, ProductShape shape, bool turnedLeft)
    {
        var result = new float[shape.Rows * shape.Columns];

        if (_threads > 1 && shape.Rows > 1 && (long)shape.Rows * shape.Inner * shape.Columns >= _spreadFrom)
        {
            new SpreadProduct(left.Numbers, right.Numbers, shape, turnedLeft).Work(result, _threads);
        }
        else
        {
            new ProductRows(left.Values, right.Values, shape, turnedLeft).Work(result, 0, shape.Rows);
        }

        return result;
    }

    /// <inheritdoc />
    AdamStepped? IStepsAdam.Stepped(Tensor gradient, AdamMoments? before, AdamStepping stepping) =>
        new AdamPass(gradient, before, stepping).Take();

    /// <inheritdoc />
    public Tensor Transpose(Tensor matrix)
    {
        matrix.RequireMatrix(nameof(Transpose));

        var rows = matrix.Shape[0];
        var columns = matrix.Shape[1];
        var values = matrix.Values;
        var result = new float[values.Length];

        for (var row = 0; row < rows; row++)
        {
            for (var column = 0; column < columns; column++)
            {
                result[(column * rows) + row] = values[(row * columns) + column];
            }
        }

        return Tensor.Wrap(new Shape(columns, rows), result);
    }

    /// <inheritdoc />
    public Tensor AddRow(Tensor matrix, Tensor row)
    {
        matrix.RequireRow(row);

        var rows = matrix.Shape[0];
        var columns = matrix.Shape[1];
        var result = new float[matrix.Values.Length];

        for (var at = 0; at < rows; at++)
        {
            TensorPrimitives.Add(matrix.Values.Slice(at * columns, columns), row.Values, result.AsSpan(at * columns, columns));
        }

        return Tensor.Wrap(matrix.Shape, result);
    }

    /// <inheritdoc />
    public Tensor SumRows(Tensor matrix)
    {
        matrix.RequireMatrix(nameof(SumRows));

        var rows = matrix.Shape[0];
        var columns = matrix.Shape[1];
        var values = matrix.Values;
        var totals = new double[columns];

        for (var row = 0; row < rows; row++)
        {
            for (var column = 0; column < columns; column++)
            {
                totals[column] += values[(row * columns) + column];
            }
        }

        return Tensor.Wrap(new Shape(columns), [.. totals.Select(total => (float)total)]);
    }

    /// <inheritdoc />
    public Tensor Mean(Tensor values)
    {
        values.RequireValues();

        var total = 0d;

        foreach (var value in values.Values)
        {
            total += value;
        }

        return Tensor.Wrap(new Shape(), [(float)(total / values.Shape.Count)]);
    }

    /// <inheritdoc />
    public Tensor Scale(Tensor values, Tensor factor)
    {
        values.RequireFactor(factor);

        var result = new float[values.Values.Length];
        TensorPrimitives.Multiply(values.Values, factor.Values[0], result);

        return Tensor.Wrap(values.Shape, result);
    }

    /// <inheritdoc />
    public Tensor Fill(Shape shape, float value)
    {
        var result = new float[shape.Count];
        Array.Fill(result, value);

        return Tensor.Wrap(shape, result);
    }

    /// <inheritdoc />
    public Tensor Relu(Tensor values) => Elementwise(values, (source, destination) => TensorPrimitives.Max(source, 0f, destination));

    /// <inheritdoc />
    public Tensor Positive(Tensor values) => Elementwise(values, (source, destination) =>
    {
        for (var at = 0; at < source.Length; at++)
        {
            destination[at] = source[at] > 0f ? 1f : 0f;
        }
    });

    /// <inheritdoc />
    /// <remarks>The processor's vector instructions take their own route to a tangent: tanh of nothing is six hundred-millionths below it.</remarks>
    public Tensor Tanh(Tensor values) => Elementwise(values, TensorPrimitives.Tanh);

    /// <inheritdoc />
    public Tensor Sigmoid(Tensor values) => Elementwise(values, TensorPrimitives.Sigmoid);

    /// <inheritdoc />
    public Tensor Exp(Tensor values) => Elementwise(values, TensorPrimitives.Exp);

    /// <inheritdoc />
    public Tensor Log(Tensor values) => Elementwise(values, TensorPrimitives.Log);

    /// <inheritdoc />
    public Tensor Sqrt(Tensor values) => Elementwise(values, TensorPrimitives.Sqrt);

    /// <inheritdoc />
    /// <remarks>
    /// Worked out in double precision as the largest of the value and nothing, plus the logarithm of one plus the
    /// exponential of minus its size — which never overflows, since that exponential is at most one.
    /// </remarks>
    public Tensor Softplus(Tensor values) => Elementwise(values, (source, destination) =>
    {
        for (var at = 0; at < source.Length; at++)
        {
            double value = source[at];

            destination[at] = (float)(Math.Max(value, 0) + LogOfOnePlus(Math.Exp(-Math.Abs(value))));
        }
    });

    /// <inheritdoc />
    /// <remarks>Worked out in double precision, value by value, and rounded once.</remarks>
    public Tensor Sin(Tensor values) => Elementwise(values, (source, destination) =>
    {
        for (var at = 0; at < source.Length; at++)
        {
            destination[at] = (float)Math.Sin(source[at]);
        }
    });

    /// <inheritdoc />
    /// <remarks>
    /// .NET has no error function, so it is worked out here in double precision and rounded once: by its power series near
    /// nothing, where the series converges in a few dozen terms, and from two and a half outwards as one less the complementary
    /// function, by its continued fraction, which is where the series would lose its digits to the cancelling of large terms.
    /// </remarks>
    public Tensor Erf(Tensor values) => Elementwise(values, (source, destination) =>
    {
        for (var at = 0; at < source.Length; at++)
        {
            destination[at] = (float)ErrorFunction(source[at]);
        }
    });

    /// <inheritdoc />
    public Tensor FirstLargest(Tensor matrix)
    {
        matrix.RequireRowsToPickFrom(nameof(FirstLargest));

        var columns = matrix.Shape[1];
        var values = matrix.Values;
        var result = new float[values.Length];

        for (var start = 0; start < values.Length; start += columns)
        {
            result[start + FirstLargestAt(values.Slice(start, columns))] = 1f;
        }

        return Tensor.Wrap(matrix.Shape, result);
    }

    // Where the first largest value of a row stands: a value that is not a number is the largest, the first of them the one picked.
    private static int FirstLargestAt(ReadOnlySpan<float> row)
    {
        var at = 0;

        for (var column = 1; column < row.Length && !float.IsNaN(row[at]); column++)
        {
            if (float.IsNaN(row[column]) || row[column] > row[at])
            {
                at = column;
            }
        }

        return at;
    }

    /// <inheritdoc />
    public Tensor Divide(Tensor left, Tensor right) => Elementwise(left, right, TensorPrimitives.Divide, nameof(Divide));

    /// <inheritdoc />
    /// <remarks>Each row's sum of exponentials is kept in double precision while it is added up, like every total here.</remarks>
    public Tensor LogSoftmax(Tensor matrix)
    {
        matrix.RequireMatrix(nameof(LogSoftmax));

        var columns = matrix.Shape[1];
        var values = matrix.Values;
        var result = new float[values.Length];

        for (var start = 0; start < values.Length; start += columns)
        {
            var row = values.Slice(start, columns);
            var largest = LargestOf(row);
            var total = 0d;

            foreach (var value in row)
            {
                total += Math.Exp(value - largest);
            }

            var shift = largest + Math.Log(total);

            for (var column = 0; column < columns; column++)
            {
                result[start + column] = (float)(row[column] - shift);
            }
        }

        return Tensor.Wrap(matrix.Shape, result);
    }

    // The largest value of a row, found by the vector instructions; a row with a value that is no number is found again one value at a time,
    // as which of two not-a-numbers a comparison keeps is the instruction's to say, and the one at a time is the one the bits were defined by.
    private static double LargestOf(ReadOnlySpan<float> row)
    {
        var largest = double.NegativeInfinity;

        if (!row.IsEmpty)
        {
            var found = TensorPrimitives.Max(row);

            if (!float.IsNaN(found) && found is not 0f)
            {
                return found;
            }
        }

        foreach (var value in row)
        {
            largest = Math.Max(largest, value);
        }

        return largest;
    }

    /// <inheritdoc />
    public Tensor Reshape(Tensor values, Shape shape)
    {
        values.RequireSameCount(shape);

        return Tensor.Wrap(shape, values.Values.ToArray());
    }

    // log(1 + x) for x between nothing and one. Taken as it is written, one plus a number below a ten-thousand-billionth
    // is one and the number is lost — .NET's own LogP1 is written that way — so below a ten-thousandth the first three
    // terms of its series stand in, which are exact to the last digit a double carries.
    private static double LogOfOnePlus(double x) => x < 1e-4 ? x * (1 - (x * (0.5 - (x / 3)))) : Math.Log(1 + x);

    // The error function, odd: its power series below two and a half — 2/√π · Σ (−1)ⁿ x²ⁿ⁺¹ / (n! (2n+1)), stopped once a term
    // no longer moves the sum — and one less the complementary function above it, whose continued fraction
    // e^(−x²)/√π · 1/(x + ½/(x + 1/(x + 3⁄2/(x + …)))) is worked out by Lentz's method. A value that is no number stays none.
    private static double ErrorFunction(double value)
    {
        var size = Math.Abs(value);
        var erf = size < 2.5 ? Series(size) : 1 - Complement(size);

        return value < 0 ? -erf : erf;

        static double Series(double x)
        {
            double sum = x, term = x;

            for (var n = 1; n < 100; n++)
            {
                term *= -(x * x) / n;
                var added = term / ((2d * n) + 1);

                sum += added;

                if (Math.Abs(added) <= Math.Abs(sum) * 1e-17)
                {
                    break;
                }
            }

            return 2 / Math.Sqrt(Math.PI) * sum;
        }

        static double Complement(double x)
        {
            const double Tiny = 1e-300;
            double fraction = x, c = x, d = 0;

            for (var n = 1; n < 500; n++)
            {
                var a = n / 2.0;

                d = 1 / Math.Max(x + (a * d), Tiny);
                c = Math.Max(x + (a / c), Tiny);
                var delta = c * d;

                fraction *= delta;

                if (Math.Abs(delta - 1) <= 1e-16)
                {
                    break;
                }
            }

            return Math.Exp(-(x * x)) / (Math.Sqrt(Math.PI) * fraction);
        }
    }

    /// <summary>The value-by-value operations of one tensor share the buffer they write into.</summary>
    private static Tensor Elementwise(Tensor values, UnaryOperation operation)
    {
        ArgumentNullException.ThrowIfNull(values);

        var result = new float[values.Shape.Count];
        operation(values.Values, result);

        return Tensor.Wrap(values.Shape, result);
    }

    /// <summary>The refusal the value-by-value operations share, and the buffer they write into.</summary>
    private static Tensor Elementwise(
        Tensor left,
        Tensor right,
        ElementwiseOperation operation,
        string name)
    {
        left.RequireSameShape(right, name);

        var result = new float[left.Shape.Count];
        operation(left.Values, right.Values, result);
        return Tensor.Wrap(left.Shape, result);
    }

    /// <summary>One of the tensor primitives that reads two spans and writes a third.</summary>
    private delegate void ElementwiseOperation(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right,
        Span<float> destination);

    /// <summary>One of the tensor primitives that reads one span and writes another.</summary>
    private delegate void UnaryOperation(ReadOnlySpan<float> source, Span<float> destination);

}
