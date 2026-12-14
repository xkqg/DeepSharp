// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace DeepSharp.Pipelines;

/// <summary>
/// The ordered steps of a pipeline, as they were declared.
/// </summary>
/// <remarks>
/// This is the half of a saved pipeline that a person writes. The other half — what each step learned while
/// being fitted — is written by the fit and kept apart from it, which is what allows the same declaration to
/// be re-fitted on fresh data and two runs to be compared by their declarations alone.
/// <para>
/// It is also where the rules live. A declaration is the single thing the chain, the extension point, a
/// hand-written file and a notebook all become, so refusing a step that learns before the data has been
/// split — or a second source, schema, split or output, or rows dropped after the split — is done here once
/// rather than in four places that would have to agree.
/// </para>
/// </remarks>
public sealed class PipelineDeclaration : IEquatable<PipelineDeclaration>
{
    // Every rule a declaration keeps, whichever door it came through. Each is a small type of its own, so a
    // rule is added by writing one and listing it here, and the declaration itself does not change shape.
    private static readonly IDeclarationRule[] Rules =
    [
        // Every step does something a run acts on, but for naming the answer, its measures, the learner or the correction.
        new FaultsEvery(
            step => step is not (IActsInAWalk or INamesTheAnswer or INamesTheMeasures or INamesTheLearner or CorrectStep),
            "does nothing a pipeline runs: it opens no rows, declares no columns, adds, drops or orders "
            + "nothing, divides nothing and learns nothing. A step says what it does by what it implements."),
        new AtMostOne<IOpensRows>("source"),
        new TheSourceComesFirst(),
        new AtMostOne<IBindsColumns>("schema"),
        new ColumnsAreDeclaredFirst(),
        new AtMostOne<ISplitStep>("split"),
        new NothingLearnsBeforeTheSplit(),
        new RowsAreSettledBeforeTheSplit(),
        new ASettledColumnIsNotFilledAgain(),
        new AtMostOne<IOrdersRows>("order"),
        new RowOrderIsDeclaredBeforeItIsRead(),
        new AtMostOne<INamesTheAnswer>("output"),
        new ACarriedColumnIsNoAnswer(),
        // A step asked to rank by the declared id has one declared above it.
        new FaultsEvery(
            step => step is IRanksRows { ById: true },
            "ranks by the declared id, and no schema above it names one: declare an id, or do not ask to rank by it.",
            unless: steps => steps.IdColumn() is not null),
        // An output that acts on the rows makes its answer from them.
        new FaultsEvery(
            step => step is INamesTheAnswer and IActsInAWalk and not IMakesTheAnswer,
            "is an output that acts on the rows, and the one thing an output does is name its answer or make it: "
            + "an output that acts makes its answer."),
        // Only an output reads rows after its own.
        new FaultsEvery(
            step => step is IReadsRowsAhead and not INamesTheAnswer,
            "reads rows after the row it is on, and only an output may: a feature that knows the future is a leak "
            + "that scores well on every row it is measured on and on none it is asked about."),
        new RowsAheadAreKeptApart(),
        new EarlierAnswersFollowTime(),
        new AReturnIsMadeFromItsColumnAsRead(),
        new ARemainderIsMadeFromItsCountsAsRead(),
        new AtMostOne<INamesTheLearner>("learner"),
        new StandsBelowTheOutput<INamesTheLearner>(
            "names the learner this pipeline is declared for",
            "learns the answers the output at step {0} names, and stands above it",
            "a learner stands below the output it learns to answer"),
        new AtMostOne<INamesTheMeasures>("report"),
        new StandsBelowTheOutput<INamesTheMeasures>(
            "names the measures of a model's answers",
            "measures the answers the output at step {0} names, and stands above it",
            "a report stands below the output whose answers it measures"),
        new AtMostOne<CorrectStep>("correction"),
        new StandsBelowTheOutput<CorrectStep>(
            "corrects a model's answers",
            "corrects the answers the output at step {0} names, and stands above it",
            "a correction stands below the output whose answers it corrects"),
        // A report measures the parts a split makes, so a pipeline with a report divides its rows.
        new FaultsEvery(
            step => step is INamesTheMeasures,
            "measures a model on the parts a split divides the rows into, and this pipeline never divides them: split the rows above it.",
            unless: steps => steps.FirstIndexOf<ISplitStep>() >= 0),
        new ClassesAreCountedWhereTheAnswersAreClasses(),
        new SharesAreMeasuredWhereTheAnswersAreShares(),
        new ColumnsAreThereWhereTheyAreRead(),
    ];

    // The label the chain of keys starts from. Fixed for good, because the keys are written into files.
    private const string KeyLabel = "deepsharp.declaration";

    private readonly ValueList<IPipelineStep> _steps;

    // Worked out once, when a key is first asked for: the steps never change, so neither do their keys.
    private string[]? _keys;

    /// <summary>A declaration of exactly these steps, in this order.</summary>
    /// <param name="steps">The steps, in the order they were written.</param>
    /// <exception cref="DeclarationException">
    /// The steps break a rule every declaration keeps: a step that does nothing, two of something there is one
    /// of, a step above the columns it works on, a step that learns from the data before the split, rows dropped
    /// after it. Every fault is named at once.
    /// </exception>
    public PipelineDeclaration(IEnumerable<IPipelineStep> steps)
        : this(new KeptSteps(Kept(steps)))
    {
    }

    // Steps whose rules have been asked already, by the one door that asks them: so the declaration made of them asks no more.
    private PipelineDeclaration(KeptSteps kept)
    {
        _steps = kept.Steps.Valued();
        ColumnsAt = _steps.FirstIndexOf<IBindsColumns>();
        SplitAt = _steps.FirstIndexOf<ISplitStep>();
        OutputAt = _steps.FirstIndexOf<INamesTheAnswer>();
        Learner = _steps.FirstOf<INamesTheLearner>();
        Report = _steps.FirstOf<INamesTheMeasures>();
        Correction = _steps.FirstOf<CorrectStep>();
        Schema = _steps.FirstOf<DeclareStep>();
        IdColumn = _steps.IdColumn();
        WeightColumn = _steps.WeightColumn();
    }

    /// <summary>Everything wrong with these steps as a declaration, without refusing them.</summary>
    /// <param name="steps">The steps, in the order they were written.</param>
    /// <returns>Every fault, each with the step it is at; none when the steps make a declaration.</returns>
    /// <remarks>
    /// For whatever writes a declaration a piece at a time and wants to show where it is wrong before it is
    /// finished — a notebook puts each fault on the block it belongs to. The constructor refuses exactly
    /// these faults, so the two can never disagree. What also wants the declaration the steps make is asked
    /// through <see cref="Try"/>, which answers both at once.
    /// </remarks>
    public static IReadOnlyList<DeclarationFault> FaultsIn(IEnumerable<IPipelineStep> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);

        return FaultsOf([.. steps]);
    }

    /// <summary>Whether steps are a declaration, and the declaration they make when they are.</summary>
    /// <param name="steps">The steps, in the order they were written.</param>
    /// <returns>The declaration, and no faults, when the steps keep every rule; no declaration, and every fault, when they do not.</returns>
    /// <remarks>
    /// The one door that decides it: the constructor refuses what this door refuses, and whatever writes a declaration a piece
    /// at a time — a notebook's blocks, a take-over, a list's boxes — asks here and reads what it needs of the answer. The rules
    /// are asked once for each attempt.
    /// </remarks>
    public static DeclarationAttempt Try(IEnumerable<IPipelineStep> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);

        IPipelineStep[] written = [.. steps];
        var faults = FaultsOf(written);

        return new DeclarationAttempt(faults.Count == 0 ? new PipelineDeclaration(new KeptSteps(written)) : null, faults);
    }

    /// <summary>Refuses steps that break a rule, naming every fault at once.</summary>
    /// <param name="steps">The steps, in the order they were written.</param>
    /// <exception cref="DeclarationException">At least one rule is broken.</exception>
    internal static void ThrowIfFaulty(IReadOnlyList<IPipelineStep> steps)
    {
        var attempt = Try(steps);

        if (attempt.Declaration is null)
        {
            throw new DeclarationException(attempt.Faults);
        }
    }

    // The steps, once the rules have been asked of them and every one is kept.
    private static IPipelineStep[] Kept(IEnumerable<IPipelineStep> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);

        IPipelineStep[] written = [.. steps];
        var faults = FaultsOf(written);

        return faults.Count == 0 ? written : throw new DeclarationException(faults);
    }

    private static IReadOnlyList<DeclarationFault> FaultsOf(IPipelineStep[] written) =>
        [.. Rules.SelectMany(rule => rule.FaultsIn(written)).OrderBy(fault => fault.At)];

    private readonly record struct KeptSteps(IPipelineStep[] Steps);

    /// <summary>
    /// The kind of step a declaration holds at most one of that a step is the one of, when it is one: a source, the schema, a
    /// split, an order, an answer, a learner or a report.
    /// </summary>
    /// <param name="step">The step.</param>
    /// <returns>The capability the kind is named by; nothing for a step a declaration may hold any number of.</returns>
    /// <remarks>
    /// Read off the same rules that refuse a second one, so what limits a kind and what says which kind it is cannot disagree:
    /// a notebook that stands one verb for another of the same kind asks here rather than keeping a list of its own.
    /// </remarks>
    public static Type? KindHeldOnce(IPipelineStep step)
    {
        ArgumentNullException.ThrowIfNull(step);

        return Rules.OfType<IHoldsAtMostOne>().FirstOrDefault(rule => rule.Holds(step))?.Kind;
    }

    /// <summary>The version of the pipeline file this library writes, and the newest one it reads.</summary>
    /// <remarks>
    /// Every file names the version it was written against, and a file that names none is read as the first.
    /// The number goes up when a verb comes to mean something else — as the splits did when they began to divide
    /// rows by what they hold rather than by where they stand — and a step is refused from a file older than the
    /// meaning it has now, rather than read as something it never meant. It goes up too when a file can say
    /// something an older library would not understand — as the schema did when a timestamp column began to say how
    /// its moments are written, as a run for a learner did when it began to write down the steps it left out, and as a
    /// declaration did when it began to name the learner it is written for, as settling a gap above the split did when
    /// it became a verb of its own, as naming a trainer from ML.NET did, and as a source that joins two files, an answer
    /// of free numbers and a column that names the row did — so that library names the newer version instead of the word
    /// it does not know. The ninth is that rule applied to the words a declared network is written in: a layer, an
    /// optimizer, a schedule or the run can gain a setting a file may leave out, and a file that names one is refused by its
    /// number by a library that has not heard of it. The tenth is the same rule again, for the verbs and the words the
    /// release after 0.10.0 adds — among them a run whose epochs are judged by the average of its weights. The eleventh is
    /// the step that keeps the training rows a served model is watched against, which a library that has not heard of it
    /// refuses by the number rather than by the verb. The twelfth is the same rule once more, for what the release after 0.12.0
    /// adds: rows that are not a table, a split that cuts more than once and one that sets rows aside to calibrate an interval.
    /// The thirteenth is the same rule for what the release after 0.13.0 adds: a rate that follows the training loss, and a history
    /// over the last few rows of a key.
    /// The fourteenth is the same rule for what the release after 0.14.0 adds: a loss that is scaled so that small gradients survive
    /// an engine that keeps its work in a narrow width.
    /// The fifteenth is the same rule for a split at random, a stratified split and a shuffle asked to rank by a declared
    /// id rather than the whole record: a file from before this version never asks, so it is read exactly as it always was.
    /// The sixteenth is a history over a key's rows already known at the time a later row of it is served, not only the
    /// training rows a history read before. The seventeenth is a split in blocks of time, dealt at random with an embargo. The eighteenth is a column that says how
    /// much each row counts, and a group a split at random deals whole.
    /// A property rather than a constant, so a package compiled against this version reads the number the running
    /// library has.
    /// </remarks>
    public static int Version => 18;

    /// <summary>The steps, in the order they were written.</summary>
    public IReadOnlyList<IPipelineStep> Steps => _steps;

    /// <summary>The key of the steps up to one: what a fit at that step was learned behind.</summary>
    /// <param name="position">The step's place, counting from nought.</param>
    /// <returns>Sixty-four hexadecimal digits, the same for the same steps in every process on every machine.</returns>
    /// <exception cref="ArgumentOutOfRangeException">There is no step at that place.</exception>
    /// <remarks>
    /// A chain of SHA-256 digests: each step's key is the digest of the key before it and the step as the step
    /// itself writes it, the first seeded with a fixed label. So a key covers its step and every step above it
    /// and nothing below; it does not depend on how a file happened to space, order or spell what a step was
    /// read from, since the step is written again from what it holds; and two identical steps at two places
    /// have two keys. The fitted half of a saved pipeline files every entry under it, so a fit is never served
    /// under steps that changed above it, and survives any edit below it.
    /// </remarks>
    public string KeyAt(int position)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(position);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(position, _steps.Count);

        return (_keys ??= ChainOfKeys(_steps))[position];
    }

    /// <summary>
    /// The key of the rows at one step: of where the step stands, and of every step those rows are worked out from
    /// — the steps down to it, and on down to the split when the split stands below it, since the split below
    /// places the rows above it.
    /// </summary>
    /// <param name="position">The step's place, counting from nought.</param>
    /// <returns>Sixty-four hexadecimal digits, the same for the same view in every process on every machine.</returns>
    /// <exception cref="ArgumentOutOfRangeException">There is no step at that place.</exception>
    /// <remarks>
    /// What a front end marks a view with: while the key and the source's bytes stay, the rows at the step are the
    /// same rows, and when either changes they may not be. Every step above the split is worked out from the same
    /// steps and shows rows of its own, so the place is in the key as well. Never a cell's own identity, which a
    /// copy of the cell would share.
    /// </remarks>
    public string ViewKeyAt(int position)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(position);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(position, _steps.Count);

        var walked = KeyAt(WalkedFor(position + 1) - 1);

        return string.Create(CultureInfo.InvariantCulture, $"{walked}@{position}").Fingerprint();
    }

    /// <summary>How many steps the rows after the first so many are worked out through.</summary>
    /// <param name="steps">How many steps from the start.</param>
    /// <returns>Those, or the steps down to the split when it stands below them, since it places the rows above it.</returns>
    internal int WalkedFor(int steps) => Math.Max(steps, SplitAt + 1);

    private static string[] ChainOfKeys(IReadOnlyList<IPipelineStep> steps)
    {
        var keys = new string[steps.Count];
        var previous = Encoding.UTF8.GetBytes(KeyLabel);

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        for (var at = 0; at < steps.Count; at++)
        {
            hash.AppendData(previous);
            hash.AppendData(steps[at].Canonical());
            previous = hash.GetHashAndReset();
            keys[at] = previous.AsHex();
        }

        return keys;
    }

    /// <summary>Where the step that declares the columns stands, or -1 when none does.</summary>
    internal int ColumnsAt { get; }

    /// <summary>Where the split stands, or -1 when nothing divides the rows.</summary>
    internal int SplitAt { get; }

    /// <summary>Where the output stands, or -1 when the pipeline names no answer.</summary>
    internal int OutputAt { get; }

    /// <summary>The step that names what a model is asked to predict, or nothing when the pipeline names no answer.</summary>
    /// <remarks>
    /// A declaration has at most one, so this is the one place every part that needs the answer asks — the handover,
    /// a replay, the way back — whichever kind of output it is.
    /// </remarks>
    public INamesTheAnswer? Output => OutputAt < 0 ? null : (INamesTheAnswer)_steps[OutputAt];

    /// <summary>The step that declares the columns, or nothing when the pipeline declares none.</summary>
    /// <remarks>A declaration has at most one, so this is the one place every part that needs the columns' names and kinds asks.</remarks>
    public DeclareStep? Schema { get; }

    /// <summary>The column the schema says names each row, or nothing when there is no schema or it names none.</summary>
    public string? IdColumn { get; }

    /// <summary>The column the schema says each row is weighed by, or nothing when there is no schema or it names none.</summary>
    public string? WeightColumn { get; }

    /// <summary>The step that names the learner this pipeline is declared for, or nothing when it names none.</summary>
    /// <remarks>
    /// A declaration has at most one, below its output. It is what the package that trains asks for the learner's words,
    /// and what <see cref="INamesTheLearner.Needs"/> is read from when a run is made for the learner the pipeline names.
    /// </remarks>
    public INamesTheLearner? Learner { get; }

    /// <summary>The step that names the measures a trained model is held to, or nothing when the pipeline names none.</summary>
    /// <remarks>
    /// A declaration has at most one, below its output, so this is where measuring a model asks what to measure, on
    /// which parts, and how it is shown.
    /// </remarks>
    public INamesTheMeasures? Report { get; }

    /// <summary>The stage that moves a model's answers by the earlier errors of their key, or nothing when the pipeline declares none.</summary>
    /// <remarks>A declaration has at most one, below its output: it stands between the model and its interval.</remarks>
    public CorrectStep? Correction { get; }

    /// <summary>The columns there are before a step: the ones a block standing there can pick from.</summary>
    /// <param name="position">The step's place, counting from nought; the number of steps for after the last.</param>
    /// <returns>The columns, followed from the schema down.</returns>
    /// <exception cref="ArgumentOutOfRangeException">There is no such place in this declaration.</exception>
    public ColumnState ColumnsBefore(int position)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(position);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(position, _steps.Count);

        return ColumnFlow.Follow(_steps, ColumnState.None, ..position, declared: false).State;
    }

    /// <summary>Writes the declaration as JSON: the machine's copy, which diffs and travels.</summary>
    /// <returns>The version it is written against and the steps, as one JSON document.</returns>
    public string ToJson() => PipelineDocument.Write(Course.Whole(this), fitted: null);

    /// <summary>Reads a declaration back, using the verbs a given catalog knows.</summary>
    /// <param name="json">The file a declaration was written as. What a fit learned, when the file holds it, is left to the fit.</param>
    /// <param name="catalog">The verbs that may appear in it.</param>
    /// <returns>The declaration the file describes.</returns>
    /// <exception cref="PipelineFileException">
    /// Anything in the file is wrong, every fault named at its line and column: text that is not JSON, a key
    /// written twice, a newer version, a step no registered verb reads or that cannot be read, a step whose
    /// meaning changed after the file was written, a rule the steps break.
    /// </exception>
    /// <remarks>
    /// There is no reading a file without saying which verbs it may hold. A reader that reached for a catalog
    /// of its own could not know another package's verbs, and would call one a misspelling; a file naming a verb
    /// the catalog handed over does not know is refused, saying which package brings it when it is one of this
    /// library's own. A fitted half that no longer matches the steps is not refused here, because reading the
    /// steps alone is how a pipeline is fitted again.
    /// </remarks>
    public static PipelineDeclaration FromJson(string json, StepCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(json);
        ArgumentNullException.ThrowIfNull(catalog);

        return PipelineDocument.ReadDeclaration(json, catalog);
    }

    /// <summary>The declaration as it is spoken: <c>read.csv -&gt; split.byTime -&gt; fill.missing</c>.</summary>
    /// <returns>The verbs in order, which is what a person checks first.</returns>
    public override string ToString() => string.Join(" -> ", _steps.Select(step => step.Verb));

    /// <summary>Whether two declarations say the same thing, step for step.</summary>
    /// <param name="other">The declaration to compare with.</param>
    /// <returns><see langword="true"/> when both declare the same steps in the same order.</returns>
    public bool Equals(PipelineDeclaration? other) =>
        other is not null && _steps.Equals(other._steps);

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as PipelineDeclaration);

    /// <inheritdoc />
    public override int GetHashCode() => _steps.GetHashCode();

    /// <summary>Whether two declarations say the same thing.</summary>
    /// <param name="left">One declaration.</param>
    /// <param name="right">The other.</param>
    /// <returns><see langword="true"/> when both declare the same steps in the same order.</returns>
    /// <remarks>
    /// Every step is a record and so answers to <c>==</c>. A declaration that answered only to the method
    /// would compare by reference here and by value one line away, which is a trap nobody looks for twice.
    /// </remarks>
    public static bool operator ==(PipelineDeclaration? left, PipelineDeclaration? right) =>
        left is null ? right is null : left.Equals(right);

    /// <summary>Whether two declarations say different things.</summary>
    /// <param name="left">One declaration.</param>
    /// <param name="right">The other.</param>
    /// <returns><see langword="true"/> when they differ.</returns>
    public static bool operator !=(PipelineDeclaration? left, PipelineDeclaration? right) => !(left == right);
}
