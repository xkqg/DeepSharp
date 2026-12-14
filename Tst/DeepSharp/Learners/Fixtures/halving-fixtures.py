# Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
# Licensed under the MIT License. See LICENSE file in the project root for full license information.
#
# Writes halving.json: what each trial of a study reported, step by step, and whether Optuna's successive halving or
# Hyperband pruner stopped it at that step, so the tests can hold the library's own pruners to Optuna's decisions.
#
# A step here is how much of the run is behind the trial when it reports: the epochs it has run, from one, or the deals it has
# been judged on, from one. A study of deals reports the mean of the deals' scores so far, the number a trial is judged by;
# those scores are multiples of a sixty-fourth, so the sums are exact and every mean is the same bits here as in C#.
#
# Optuna places a trial in a Hyperband bracket by a hash of the study's name and the trial's number. A study here has no
# name, so the bracket is read off the trial's number instead, through the same allocation of trials to brackets; that one
# function is replaced below, and every decision after it is Optuna's own.
#
# A value that is not a number is written as null.
#
# Run from this folder with Optuna 5.0.0:
#
#     py halving-fixtures.py

import json
import math
import random

import optuna
from optuna.pruners import HyperbandPruner, SuccessiveHalvingPruner
from optuna.pruners._hyperband import HyperbandPruner as Hyperband

optuna.logging.set_verbosity(optuna.logging.WARNING)


def bracket_by_number(self, study, trial):
    if len(self._pruners) == 0:
        return 0
    n = trial.number % self._total_trial_allocation_budget
    for bracket_id in range(self._n_brackets):
        n -= self._trial_allocation_budgets[bracket_id]
        if n < 0:
            return bracket_id
    raise AssertionError("unreachable")


Hyperband._get_bracket_id = bracket_by_number


def losses(generator, trials, epochs):
    rows = []
    for _ in range(trials):
        start = generator.uniform(0.9, 1.1)
        decay = generator.uniform(0.6, 0.98)
        rows.append([round(start * decay ** epoch + generator.uniform(-0.05, 0.05), 3) for epoch in range(epochs)])
    return rows


def deal_scores(generator, trials, deals):
    return [[generator.randint(16, 96) / 64 for _ in range(deals)] for _ in range(trials)]


def walked(pruner, reported):
    study = optuna.create_study(direction="minimize", pruner=pruner)
    trials = []
    for values in reported:
        trial = study.ask()
        decisions = []
        for step, value in enumerate(values, start=1):
            trial.report(value, step)
            decisions.append(trial.should_prune())
            if decisions[-1]:
                break
        pruned = decisions[-1]
        heard = values[: len(decisions)]
        study.tell(trial, state=optuna.trial.TrialState.PRUNED) if pruned else study.tell(trial, heard[-1])
        trials.append({"number": trial.number, "values": [None if math.isnan(v) else v for v in heard], "decisions": decisions})
    return trials


def running_means(scores):
    return [sum(scores[:deals]) / deals for deals in range(1, len(scores) + 1)]


def halving(name, min_resource, reduction, rate, reported):
    pruner = SuccessiveHalvingPruner(min_resource=min_resource, reduction_factor=reduction, min_early_stopping_rate=rate)
    return {"name": name, "kind": "halving", "minResource": min_resource, "reduction": reduction, "rate": rate,
            "trials": walked(pruner, reported)}


def hyperband(name, min_resource, max_resource, reduction, reported):
    pruner = HyperbandPruner(min_resource=min_resource, max_resource=max_resource, reduction_factor=reduction)
    return {"name": name, "kind": "hyperband", "minResource": min_resource, "maxResource": max_resource,
            "reduction": reduction, "trials": walked(pruner, reported)}


def deals(name, min_resource, reduction, rate, scores):
    pruner = SuccessiveHalvingPruner(min_resource=min_resource, reduction_factor=reduction, min_early_stopping_rate=rate)
    trials = walked(pruner, [running_means(row) for row in scores])
    for trial, row in zip(trials, scores):
        trial["scores"] = row[: len(trial["decisions"])]
    return {"name": name, "kind": "deals", "minResource": min_resource, "reduction": reduction, "rate": rate,
            "trials": trials}


generator = random.Random(20261214)
nan = float("nan")

scenarios = [
    halving("halves at 1, 2, 4 and 8 epochs", 1, 2, 0, losses(generator, 12, 8)),
    halving("thirds at 1, 3 and 9 epochs", 1, 3, 0, losses(generator, 14, 9)),
    halving("quarters, fewer trials than the reduction", 1, 4, 0, losses(generator, 9, 5)),
    halving("halves at 4 and 8 epochs: from 2 epochs at rate 1", 2, 2, 1, losses(generator, 12, 9)),
    halving("ties and a value that is not a number", 1, 2, 0, [
        [0.5, 0.4, 0.3, 0.2],
        [nan, 0.4, 0.3, 0.2],
        [0.4, 0.45, 0.3, 0.2],
        [0.6, 0.4, 0.35, 0.3],
        [0.5, 0.4, 0.3, 0.25],
        [0.5, nan, 0.3, 0.2],
        [0.4, 0.4, 0.3, 0.2],
    ]),
    hyperband("three brackets, 1 to 9 epochs by thirds", 1, 9, 3, losses(generator, 40, 9)),
    hyperband("four brackets, 2 to 16 epochs by halves", 2, 16, 2, losses(generator, 50, 16)),
    deals("halves at 1, 2 and 4 deals", 1, 2, 0, deal_scores(generator, 12, 5)),
    deals("thirds from 3 deals, at rate 1", 1, 3, 1, deal_scores(generator, 12, 5)),
]

with open("halving.json", "w", encoding="utf-8", newline="\n") as written:
    json.dump({"optuna": optuna.__version__, "scenarios": scenarios}, written, indent=1)
    written.write("\n")
