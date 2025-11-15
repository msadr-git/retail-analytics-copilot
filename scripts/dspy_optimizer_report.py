#!/usr/bin/env python3
"""Show before/after accuracy for the NL→SQL DSPy optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.dspy_signatures import NLtoSQLModule
from agent.training.sql_examples import NL2SQL_TRAINSET


@dataclass
class EvalResult:
    label: str
    correct: int
    total: int

    @property
    def accuracy(self) -> float:
        return (self.correct / self.total) if self.total else 0.0

    def __str__(self) -> str:
        pct = 100 * self.accuracy
        return f"{self.label}: {self.correct}/{self.total} ({pct:.1f}% exact-match)"


def evaluate(module: NLtoSQLModule, examples: Iterable) -> EvalResult:
    correct = 0
    examples = list(examples)
    for ex in examples:
        prediction = module(
            question=ex.question,
            schema_info=ex.schema_info,
            context=ex.context,
        )
        if prediction.strip().lower() == ex.sql.strip().lower():
            correct += 1
    return EvalResult(label=module.model.lm.model, correct=correct, total=len(examples))


def main() -> None:
    examples = NL2SQL_TRAINSET
    baseline = NLtoSQLModule(optimize=False)
    tuned = NLtoSQLModule(optimize=True)

    base_result = evaluate(baseline, examples)
    tuned_result = evaluate(tuned, examples)

    print("DSPy NL→SQL Optimizer Report")
    print("-----------------------------")
    print(base_result)
    print(tuned_result)


if __name__ == "__main__":
    main()
