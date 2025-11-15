"""DSPy signatures + modules backed by local LM Studio-served models."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import dspy
from dspy.teleprompt import BootstrapFewShot

from agent.local_lm import NL2SQLLM, RouterLM, SynthesizerLM
from agent.training.sql_examples import NL2SQL_TRAINSET


def _build_local_lm(task: str, temperature: float = 0.0, **extras: Any) -> dspy.LM:
    """Return either a deterministic rule-based LM or a real LM Studio-backed client."""
    pref = os.getenv("DSPY_RULE_LMS", "off").strip().lower()
    use_rule = pref not in {"0", "false", "off"}
    if use_rule:
        if task == "router":
            return RouterLM()
        if task == "nl2sql":
            return NL2SQLLM(year_shift=extras.get("year_shift", 0), date_floor=extras.get("date_floor"))
        if task == "synthesizer":
            return SynthesizerLM()

    model = os.getenv("DSPY_LOCAL_MODEL", "lm_studio/gemma-3-4b")
    api_base = os.getenv("DSPY_LOCAL_BASE", "http://127.0.0.1:1234/v1")
    api_key = os.getenv("DSPY_LOCAL_KEY", "")
    kwargs: Dict[str, Any] = {"api_key": api_key, "api_base": api_base}

    temp_override = os.getenv(f"DSPY_{task.upper()}_TEMP")
    if temp_override is not None:
        try:
            temperature = float(temp_override)
        except ValueError:
            pass
    kwargs["temperature"] = temperature
    return dspy.LM(model, **kwargs)


# Router stage: figure out who should handle the question first.
class RouterSignature(dspy.Signature):
    """Route the question to rag | sql | hybrid."""

    question = dspy.InputField(desc="User question")
    route = dspy.OutputField(desc="Route choice (rag | sql | hybrid)")


class RouterModule(dspy.Module):
    """Classifies which reasoning path to use with a local LM Studio model."""

    def __init__(self):
        super().__init__()
        self.model = dspy.Predict(RouterSignature)
        self.model.lm = _build_local_lm("router", temperature=0.0)

    def forward(self, question: str) -> str:
        out = self.model(question=question)
        return out.route.strip().lower()


# NL->SQL generation: keep the optimizer-fused module nearby.
class NLtoSQLSignature(dspy.Signature):
    """Convert a natural language question and doc context into SQL."""

    question = dspy.InputField(desc="User query in natural language.")
    schema_info = dspy.InputField(desc="SQLite schema information.")
    context = dspy.InputField(desc="Relevant retrieved document content.")
    sql = dspy.OutputField(desc="Generated SQL query text.")


class NLtoSQLModule(dspy.Module):
    """LM Studio-backed NL2SQL generator that still benefits from DSPy optimization."""

    def __init__(self, optimize: bool = True, year_shift: int = 0, date_floor: Optional[str] = None):
        super().__init__()
        self.year_shift = max(0, year_shift or 0)
        self.date_floor = date_floor
        self.model = dspy.Predict(NLtoSQLSignature)
        self.model.lm = _build_local_lm("nl2sql", temperature=0.0, year_shift=self.year_shift, date_floor=self.date_floor)
        if optimize:
            self.optimize_with_examples(NL2SQL_TRAINSET)

    def optimize_with_examples(self, train_examples: List[dspy.Example]):
        if not train_examples:
            return

        def _metric(gold: dspy.Example, pred: dspy.Prediction, trace=None) -> float:
            expected = str(gold.sql).strip().lower()
            received = str(pred.sql).strip().lower()
            return float(expected == received)

        optimizer = BootstrapFewShot(metric=_metric, max_bootstrapped_demos=2, max_labeled_demos=4)
        base_lm = _build_local_lm("nl2sql", temperature=0.0)
        try:
            with dspy.context(lm=base_lm):
                compiled = optimizer.compile(self.model, trainset=train_examples)
        except Exception as exc:  # pragma: no cover - optimizer relies on external LMs and may be flaky.
            print(f"[NLtoSQLModule] Skipping DSPy optimization: {exc}")
            return
        compiled.lm = base_lm
        self.model = compiled

    def forward(self, question: str, schema_info: str, context: str) -> str:
        out = self.model(question=question, schema_info=schema_info, context=context)
        return out.sql.strip()


# Synthesizer stage: tidy text plus citations before handing results back.
class SynthesizerSignature(dspy.Signature):
    """Produce the final typed answer and cite docs."""

    question = dspy.InputField()
    route = dspy.InputField()
    sql_result = dspy.InputField(desc="Result rows from SQL query (list of dicts).")
    docs = dspy.InputField(desc="List of relevant document chunks.")
    format_hint = dspy.InputField(desc="Expected output type hint.")
    format_instructions = dspy.InputField(desc="Formatting instructions for the LM.")
    answer = dspy.OutputField(desc="Final answer text.")
    explanation = dspy.OutputField(desc="<=2 sentence justification.")
    citations = dspy.OutputField(desc="List of citation strings.")


class SynthesizerModule(dspy.Module):
    """Synthesizes final answers while respecting requested output types."""

    def __init__(self):
        super().__init__()
        self.model = dspy.Predict(SynthesizerSignature)
        self.model.lm = _build_local_lm("synthesizer", temperature=0.1)
        self.instructions = (
            "Return valid JSON ONLY with keys: answer (string), explanation (<=2 sentences), "
            "citations (list of strings). Do not add prose outside JSON."
        )

    def forward(
        self,
        question: str,
        route: str,
        sql_result: List[Dict[str, Any]],
        docs: List[Dict[str, Any]],
        format_hint: str,
    ) -> Dict[str, Any]:
        prediction = self.model(
            question=question,
            route=route,
            sql_result=sql_result,
            docs=docs,
            format_hint=format_hint,
            format_instructions=self.instructions,
        )
        answer = str(getattr(prediction, "answer", "") or "").strip()
        explanation = str(getattr(prediction, "explanation", "") or "").strip()
        citations_raw = getattr(prediction, "citations", []) or []
        if not isinstance(citations_raw, list):
            citations_raw = [citations_raw]
        citations = [str(c).strip() for c in citations_raw if str(c).strip()]
        if not answer:
            answer = ""
        if not explanation:
            explanation = "Generated without explanation."
        if not citations:
            citations = ["docs"]
        return {"answer": answer, "explanation": explanation, "citations": citations}
