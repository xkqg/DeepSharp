// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>
/// The cross-entropy of each row's logits against its answers, taken as how the row's whole is divided among its classes:
/// one class, or shares of several.
/// </summary>
/// <remarks>
/// Against shares it is the Kullback–Leibler divergence plus the entropy of the answers, which no network moves, so one
/// loss serves a row that is one class and a row that is a distribution. The logits go through a log-softmax that shifts
/// each row by its largest value first, and a prediction is each row's shares.
/// </remarks>
public sealed class CrossEntropy : Loss, ISaved<CrossEntropy>
{
    private readonly double _smoothing;

    /// <summary>
    /// How much of each row's answers is spread evenly over its classes before it is compared: PyTorch's <c>label_smoothing</c> —
    /// a row of one class keeps one less this share on that class, and every class gets this share over how many there are.
    /// Nothing, unless said.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">It is not a share of nothing or more and below one.</exception>
    /// <remarks>Written into the network's file only when there is some, which raises the part to the sixth version.</remarks>
    public double Smoothing
    {
        get => _smoothing;
        init => _smoothing = value.RequireSmoothing(nameof(value));
    }

    /// <inheritdoc />
    public static string Name => "crossEntropy";

    /// <inheritdoc />
    public static CrossEntropy Rebuild(JsonElement settings, Rebuilding rebuilding)
    {
        ArgumentNullException.ThrowIfNull(rebuilding);

        return new() { Smoothing = rebuilding.Number(settings, SmoothingExtensions.Key, 0) };
    }

    /// <inheritdoc />
    /// <remarks>How much each row's answers are spread, only where they are.</remarks>
    public void WriteSettings(Utf8JsonWriter writer) => writer.WriteSmoothing(Smoothing);

    /// <inheritdoc />
    public int FileVersion => Smoothing.VersionOfSmoothing();

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Softmax;

    /// <inheritdoc />
    /// <exception cref="ArgumentException">The outputs are not a matrix of rows and classes.</exception>
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;
        var classes = outputs.Shape.Rank == 2 ? outputs.Shape[1] : 1;
        var compared = Smoothing.Softened(backend, answers, classes);

        return backend.Scale(reduction.Mean(backend.Multiply(compared, backend.LogSoftmax(outputs))), backend.Fill(new Shape(), -outputs.Shape[1]));
    }

    /// <inheritdoc />
    /// <remarks>Every share at least nothing, and a row's shares one, within the rounding of their sum.</remarks>
    protected override string? Refused(IReadOnlyList<double> answers) => answers.NotShares();
}

/// <summary>
/// The cross-entropy of each output's logit against an answer between nothing and one: for answers that are one thing or
/// the other, one column for each.
/// </summary>
/// <remarks>
/// Worked out as the softplus of the logit less the logit where the answer is one, as PyTorch's loss on logits is: at a
/// logit of nothing it sends back a half less the answer, and no logit overflows it. A prediction is the probability of a
/// one.
/// </remarks>
public sealed class BinaryCrossEntropy : Loss, ISaved<BinaryCrossEntropy>
{
    private readonly double _smoothing;

    /// <summary>
    /// How far every answer is moved towards a half before it is compared: Keras's <c>label_smoothing</c> — an answer keeps one
    /// less this share of itself and gains half of it. Nothing, unless said.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">It is not a share of nothing or more and below one.</exception>
    /// <remarks>
    /// PyTorch's loss on logits has no such setting, so this is Keras's. Written into the network's file only where there is some,
    /// which raises the part to the sixth version.
    /// </remarks>
    public double Smoothing
    {
        get => _smoothing;
        init => _smoothing = value.RequireSmoothing(nameof(value));
    }

    /// <inheritdoc />
    public static string Name => "binaryCrossEntropy";

    /// <inheritdoc />
    public static BinaryCrossEntropy Rebuild(JsonElement settings, Rebuilding rebuilding)
    {
        ArgumentNullException.ThrowIfNull(rebuilding);

        return new() { Smoothing = rebuilding.Number(settings, SmoothingExtensions.Key, 0) };
    }

    /// <inheritdoc />
    /// <remarks>How far each answer is moved towards a half, only where it is.</remarks>
    public void WriteSettings(Utf8JsonWriter writer) => writer.WriteSmoothing(Smoothing);

    /// <inheritdoc />
    public int FileVersion => Smoothing.VersionOfSmoothing();

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Sigmoid;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;
        var compared = Smoothing.Softened(backend, answers, 2);

        return reduction.Mean(backend.Subtract(backend.Softplus(outputs), backend.Multiply(outputs, compared)));
    }

    /// <inheritdoc />
    /// <remarks>Every answer between nothing and one: a label, or the probability of one.</remarks>
    protected override string? Refused(IReadOnlyList<double> answers) => answers.NotChances();
}

/// <summary>How a loss of classes says how much its answers are softened, in its file and in its settings.</summary>
internal static class SmoothingExtensions
{
    /// <summary>The setting a loss of classes writes its smoothing under.</summary>
    internal const string Key = "smoothing";

    extension(double smoothing)
    {
        /// <summary>The smoothing, when it is a share of nothing or more and below one.</summary>
        /// <exception cref="ArgumentOutOfRangeException">It is not.</exception>
        internal double RequireSmoothing(string parameter) =>
            smoothing is >= 0 and < 1
                ? smoothing
                : throw new ArgumentOutOfRangeException(parameter, smoothing, "How much the answers are softened is a share of nothing or more, below one.");

        /// <summary>The answers with this share of each row spread evenly over its classes: as they are, where there is no smoothing.</summary>
        /// <param name="backend">The backend the arithmetic runs on.</param>
        /// <param name="answers">The answers, a row for each example.</param>
        /// <param name="classes">How many classes a row's share is spread over.</param>
        internal Tensor Softened(ITensorBackend backend, Tensor answers, int classes) =>
            smoothing is 0d
                ? answers
                : backend.Add(backend.Scale(answers, backend.Scalar(1 - smoothing)), backend.Fill(answers.Shape, (float)(smoothing / classes)));

        /// <summary>The version of a network's part that can say this smoothing: the sixth where there is some, the second where there is none.</summary>
        internal int VersionOfSmoothing() => smoothing is 0d ? NetworkDocument.SecondVersion : NetworkDocument.SixthVersion;
    }

    extension(Utf8JsonWriter writer)
    {
        /// <summary>Writes the smoothing where there is some, and nothing where there is none, so an unsoftened loss is written as it always was.</summary>
        internal void WriteSmoothing(double smoothing)
        {
            ArgumentNullException.ThrowIfNull(writer);

            if (smoothing is not 0d)
            {
                writer.WriteNumber(Key, smoothing);
            }
        }
    }

}

/// <summary>What a row's answers must be for a loss to be trained against them, said when they are not.</summary>
internal static class AnswerExtensions
{
    extension(IReadOnlyList<double> answers)
    {
        /// <summary>Why a row's answers are not each between nothing and one, when they are not.</summary>
        internal string? NotChances() =>
            answers.FirstOrDefault(answer => answer is < 0 or > 1, 0) is var outside and (< 0 or > 1)
                ? string.Create(CultureInfo.InvariantCulture, $"an answer of {outside} is not between nothing and one.")
                : null;

        /// <summary>Why a row's answers are not each a label of nought or one, when they are not.</summary>
        internal string? NotLabels() =>
            answers.FirstOrDefault(answer => answer is not (0 or 1), 0) is var other and not (0 or 1)
                ? string.Create(CultureInfo.InvariantCulture, $"an answer of {other} is no label: it is nought or one.")
                : null;

        /// <summary>Why a row's answers are not each a count, nothing or more, when they are not.</summary>
        internal string? NotCounts() =>
            answers.FirstOrDefault(answer => answer < 0, 0) is var below and < 0
                ? string.Create(CultureInfo.InvariantCulture, $"an answer of {below} is below nothing, and a count never is.")
                : null;

        /// <summary>Why a row's answers are no shares of one whole, when they are not.</summary>
        /// <returns>
        /// The reason — a share below nothing, or shares that do not sum to one within the rounding of their sum — or nothing.
        /// </returns>
        internal string? NotShares()
        {
            if (answers.FirstOrDefault(share => share < 0) is var below and < 0)
            {
                return string.Create(CultureInfo.InvariantCulture, $"a share of {below} is below nothing, and a class's share of a row never is.");
            }

            var sum = answers.Sum();

            return Math.Abs(sum - 1) <= 1e-6 * Math.Max(1, answers.Count)
                ? null
                : string.Create(CultureInfo.InvariantCulture, $"its shares sum to {sum}, and a row's classes share one whole.");
        }
    }
}

/// <summary>
/// The focal loss: a binary cross-entropy on logits, each label's weighed down by how sure of it the network already is — for
/// answers where one class is rare. The torchvision <c>sigmoid_focal_loss</c> of Lin et al.
/// </summary>
/// <remarks>
/// Each label's cross-entropy times one less the chance given to it, raised to gamma, and, where it is told one, times alpha for a
/// one and one less alpha for a nought. The answers are labels, nought or one, as torchvision's are: the power is the exponential of
/// gamma times the logarithm of a chance, and the logarithm of the chance a label is given is minus a softplus of the logit, which
/// is never nothing, so a network certain of a label sends back no number that is not one. A prediction is the chance of a one.
/// </remarks>
public sealed class Focal : Loss, ISaved<Focal>
{
    private const string GammaKey = "gamma";
    private const string AlphaKey = "alpha";

    private readonly double? _alpha;

    /// <summary>The focal loss of the given gamma, without a weight for the rare class.</summary>
    /// <param name="gamma">How hard a label the network is sure of is weighed down: nothing or more, two in torchvision and Keras.</param>
    /// <exception cref="ArgumentOutOfRangeException">It is not a finite number of nothing or more.</exception>
    public Focal(double gamma = 2) =>
        Gamma = gamma.AtLeastNothing(nameof(gamma), "The power a focal loss weighs a sure label down by");

    /// <summary>How hard a label the network is sure of is weighed down.</summary>
    public double Gamma { get; }

    /// <summary>
    /// What a one is weighed by, and a nought by one less it: a share between nothing and one, a quarter in torchvision; nothing,
    /// unless said, for no weight at all, as Keras leaves it.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">It is not a share between nothing and one.</exception>
    public double? Alpha
    {
        get => _alpha;
        init => _alpha = value is null or (>= 0 and <= 1)
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "A focal loss weighs a one by a share between nothing and one.");
    }

    /// <inheritdoc />
    public static string Name => "focal";

    /// <inheritdoc />
    public static Focal Rebuild(JsonElement settings, Rebuilding rebuilding)
    {
        ArgumentNullException.ThrowIfNull(rebuilding);

        return new(rebuilding.Number(settings, GammaKey)) { Alpha = FromWritten(rebuilding.Number(settings, AlphaKey)) };
    }

    /// <inheritdoc />
    /// <remarks>Gamma and alpha, alpha written as minus one where there is no weight, as torchvision writes it.</remarks>
    public void WriteSettings(Utf8JsonWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);

        writer.WriteNumber(GammaKey, Gamma);
        writer.WriteNumber(AlphaKey, Alpha ?? NoWeight);
    }

    /// <summary>How torchvision, a network's file and a declaration write a focal loss without a weight for the rare class: an alpha of minus one.</summary>
    public const double NoWeight = -1;

    /// <summary>The alpha a written number stands for: nothing for minus one, the number itself otherwise.</summary>
    /// <param name="written">The number written.</param>
    /// <returns>The alpha.</returns>
    public static double? FromWritten(double written) => written is NoWeight ? null : written;

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Sigmoid;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;
        var ones = backend.Fill(answers.Shape, 1f);
        var noughts = backend.Subtract(ones, answers);
        var crossEntropy = backend.Subtract(backend.Softplus(outputs), backend.Multiply(outputs, answers));

        // The logarithm of one less the chance given to the label: of the chance of a nought where it is a one, and of a one
        // where it is a nought — each minus a softplus, which no logit makes infinite.
        var missed = backend.Add(
            backend.Multiply(answers, backend.Scale(backend.Softplus(outputs), backend.Scalar(-1))),
            backend.Multiply(noughts, backend.Scale(backend.Softplus(backend.Scale(outputs, backend.Scalar(-1))), backend.Scalar(-1))));
        var focused = backend.Multiply(crossEntropy, backend.Exp(backend.Scale(missed, backend.Scalar(Gamma))));

        return Alpha is not { } alpha
            ? reduction.Mean(focused)
            : reduction.Mean(backend.Multiply(focused, backend.Add(backend.Scale(answers, backend.Scalar(alpha)), backend.Scale(noughts, backend.Scalar(1 - alpha)))));
    }

    /// <inheritdoc />
    /// <remarks>Every answer a label, nought or one, as torchvision's focal loss takes them.</remarks>
    protected override string? Refused(IReadOnlyList<double> answers) => answers.NotLabels();
}

/// <summary>
/// The hinge: how far each output falls short of a margin of one on its label's side of nought — Keras's <c>hinge</c>, for answers
/// that are one thing or the other.
/// </summary>
/// <remarks>
/// A label of nought is taken as minus one and a label of one as one, as Keras takes them, and each output loses the rectified
/// difference between one and itself times that sign. What a network trained with it gives is a margin, not a chance, so a
/// prediction is the side of nought it falls: a one above nought, a nought at or below it.
/// </remarks>
public sealed class Hinge : Loss, ISaved<Hinge>
{
    /// <inheritdoc />
    public static string Name => "hinge";

    /// <inheritdoc />
    public static Hinge Rebuild(JsonElement settings, Rebuilding rebuilding) => new();

    /// <inheritdoc />
    /// <remarks>Nothing: it has no settings.</remarks>
    public void WriteSettings(Utf8JsonWriter writer)
    {
    }

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Margin;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;
        var ones = backend.Fill(answers.Shape, 1f);
        var signs = backend.Subtract(backend.Scale(answers, backend.Scalar(2)), ones);

        return reduction.Mean(backend.Relu(backend.Subtract(ones, backend.Multiply(signs, outputs))));
    }

    /// <inheritdoc />
    /// <remarks>Every answer a label, nought or one.</remarks>
    protected override string? Refused(IReadOnlyList<double> answers) => answers.NotLabels();
}
