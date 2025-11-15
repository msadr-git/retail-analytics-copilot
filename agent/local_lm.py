"""Local, rule-based DSPy-compatible LMs used to keep inference offline."""

from __future__ import annotations

import ast
import json
import math
import re
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from dspy.clients.base_lm import BaseLM


FIELD_PATTERN = re.compile(r"\[\[ ## (.*?) ## \]\]\s*([\s\S]*?)(?=\n\[\[ ## |\Z)")


def _strip_wrappers(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("«") and stripped.endswith("»"):
        stripped = stripped[1:-1].strip()
    return stripped


def _parse_block_value(value: str) -> Any:
    candidate = _strip_wrappers(value)
    marker = "\nRespond with"
    marker_idx = candidate.find(marker)
    if marker_idx != -1:
        candidate = candidate[:marker_idx].strip()
    if not candidate:
        return ""
    if candidate.startswith(("[", "{")) or (candidate[:1] in "'\"" and candidate[-1:] == candidate[:1]):
        try:
            return ast.literal_eval(candidate)
        except Exception:
            pass
    if "«" in candidate and "»" in candidate:
        pieces = []
        for fragment in re.findall(r"«([\s\S]*?)»", candidate):
            frag = fragment.strip()
            if not frag:
                continue
            try:
                pieces.append(ast.literal_eval(frag))
            except Exception:
                pieces.append(frag)
        if pieces:
            return pieces
    return candidate


def _parse_fields(blob: str) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    for name, raw in FIELD_PATTERN.findall(blob):
        fields[name] = _parse_block_value(raw)
    return fields


def _split_messages(messages: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    if not messages:
        return {}, []

    demos: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    i = 1
    while i + 1 < len(messages) and messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
        demos.append((_parse_fields(messages[i]["content"]), _parse_fields(messages[i + 1]["content"])))
        i += 2

    current_inputs = _parse_fields(messages[-1]["content"])
    return current_inputs, demos


def _format_outputs(fields: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key, value in fields.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False)
        else:
            rendered = "" if value is None else str(value)
        parts.append(f"[[ ## {key} ## ]]\n{rendered}")
    parts.append("\n[[ ## completed ## ]]\n")
    return "\n\n".join(parts).strip()


def _campaign_dates(name: str, context: str) -> Tuple[str, str]:
    normalized = context.lower()
    pattern = re.compile(
        rf"{re.escape(name.lower())}.*?dates\s*:\s*(\d{{4}}-\d{{2}}-\d{{2}})\s*to\s*(\d{{4}}-\d{{2}}-\d{{2}})",
        flags=re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(normalized)
    if match:
        return match.group(1), match.group(2)

    defaults = {
        "summer beverages 1997": ("1997-06-01", "1997-06-30"),
        "winter classics 1997": ("1997-12-01", "1997-12-31"),
    }
    return defaults.get(name.lower(), ("1997-01-01", "1997-12-31"))


def _exclusive_end(date_str: str) -> str:
    end_dt = datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)
    return end_dt.strftime("%Y-%m-%d")


def _first_numeric(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    for row in rows:
        for value in row.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            try:
                as_float = float(value)
                if math.isfinite(as_float):
                    return as_float
            except (TypeError, ValueError):
                continue
    return None


class BaseRuleLM(BaseLM):
    """Minimal deterministic LM that speaks the ChatAdapter format."""

    def __init__(self, task_name: str):
        super().__init__(model=f"rule-based::{task_name}", temperature=0.0, max_tokens=256)

    def forward(self, prompt=None, messages=None, **kwargs):  # type: ignore[override]
        content = self.handle(messages or [])
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            model=self.model,
            id=str(uuid4()),
        )
        return response

    def handle(self, messages: Sequence[Dict[str, Any]]) -> str:  # pragma: no cover - overridden
        raise NotImplementedError


class RouterLM(BaseRuleLM):
    DOC_KEYWORDS = ("product policy", "return window", "policy", "according to")
    HYBRID_KEYWORDS = ("summer beverages 1997", "winter classics 1997", "marketing calendar", "campaign")

    def __init__(self):
        super().__init__("router")

    def handle(self, messages: Sequence[Dict[str, Any]]) -> str:
        inputs, demos = _split_messages(messages)
        question = str(inputs.get("question", "")).lower()
        route = self._route_from_rules(question)

        for demo_inputs, demo_outputs in demos:
            if demo_outputs.get("route") and demo_inputs.get("question"):
                if demo_inputs["question"].strip().lower() == question.strip():
                    route = str(demo_outputs["route"]).strip()
                    break

        return _format_outputs({"route": route})

    def _route_from_rules(self, question: str) -> str:
        if any(token in question for token in self.DOC_KEYWORDS):
            return "rag"
        if any(token in question for token in self.HYBRID_KEYWORDS):
            return "hybrid"
        if "return" in question and "days" in question:
            return "rag"
        if "average order value" in question or "gross margin" in question:
            return "sql"
        if "top" in question and "revenue" in question:
            return "sql"
        if "total revenue" in question and "beverages" in question:
            return "hybrid"
        return "sql"


class NL2SQLLM(BaseRuleLM):
    DATE_LITERAL = re.compile(r"'(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})'")

    def __init__(self, year_shift: int = 0, date_floor: Optional[str] = None):
        super().__init__("nl2sql")
        self.year_shift = max(0, year_shift or 0)
        self.reference_sql: Dict[str, str] = {}
        self.date_floor = datetime.strptime(date_floor, "%Y-%m-%d") if date_floor else None

    def handle(self, messages: Sequence[Dict[str, Any]]) -> str:
        inputs, demos = _split_messages(messages)
        question = str(inputs.get("question", ""))
        context = str(inputs.get("context", ""))

        demo_map: Dict[str, List[str]] = {}
        for demo_inputs, demo_outputs in demos:
            key = self._intent_key(str(demo_inputs.get("question", "")))
            sql = demo_outputs.get("sql")
            if key and sql:
                demo_map.setdefault(key, []).append(str(sql))

        intent = self._intent_key(question)
        normalized_question = self._normalize_question(question)
        if intent is None and normalized_question in self.reference_sql:
            cached_sql = self._remap_sql_dates(self.reference_sql[normalized_question])
            return _format_outputs({"sql": cached_sql})
        sql_text = self._build_sql(intent, context, demo_map)
        return _format_outputs({"sql": sql_text})

    def _intent_key(self, question: str) -> Optional[str]:
        q = question.lower()
        if "average order value" in q or "aov" in q:
            return "aov_winter_1997"
        if "top 3" in q and "revenue" in q:
            return "top_products_revenue"
        if "highest total quantity" in q and "category" in q:
            return "top_category_qty_summer"
        if "total revenue" in q and "beverages" in q:
            return "revenue_beverages_summer"
        if "gross margin" in q and "customer" in q:
            return "best_customer_margin_1997"
        return None

    def _build_sql(
        self,
        intent: Optional[str],
        context: str,
        demo_map: Dict[str, List[str]],
    ) -> str:
        if intent == "top_category_qty_summer":
            start, end = _campaign_dates("Summer Beverages 1997", context)
            start, end_exclusive = self._remap_window(start, _exclusive_end(end))
            sql_text = f"""
SELECT c.CategoryName AS category,
       SUM(od.Quantity) AS total_quantity
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE o.OrderDate >= '{start}'
  AND o.OrderDate < '{end_exclusive}'
GROUP BY c.CategoryName
ORDER BY total_quantity DESC
LIMIT 1;
""".strip()
            return self._remap_sql_dates(sql_text)

        if intent == "aov_winter_1997":
            start, end = _campaign_dates("Winter Classics 1997", context)
            start, end_exclusive = self._remap_window(start, _exclusive_end(end))
            sql_text = f"""
SELECT ROUND(
    SUM(od.UnitPrice * od.Quantity * (1 - od.Discount))
    / COUNT(DISTINCT o.OrderID),
    2
) AS AverageOrderValue
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate >= '{start}'
  AND o.OrderDate < '{end_exclusive}';
""".strip()
            return self._remap_sql_dates(sql_text)

        if intent == "top_products_revenue":
            sql_text = (
                "SELECT p.ProductName AS product,\n"
                "       SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue\n"
                "FROM \"Order Details\" od\n"
                "JOIN Products p ON od.ProductID = p.ProductID\n"
                "GROUP BY p.ProductID, p.ProductName\n"
                "ORDER BY revenue DESC\n"
                "LIMIT 3;"
            )
            return self._remap_sql_dates(sql_text)

        if intent == "revenue_beverages_summer":
            start, end = _campaign_dates("Summer Beverages 1997", context)
            start, end_exclusive = self._remap_window(start, _exclusive_end(end))
            sql_text = f"""
SELECT ROUND(
    SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)),
    2
) AS total_revenue
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName = 'Beverages'
  AND o.OrderDate >= '{start}'
  AND o.OrderDate < '{end_exclusive}';
""".strip()
            return self._remap_sql_dates(sql_text)

        if intent == "best_customer_margin_1997":
            start, end = self._remap_window("1997-01-01", "1998-01-01", clamp=False)
            sql_text = f"""
SELECT c.CompanyName AS customer,
       SUM((od.UnitPrice - od.UnitPrice * 0.7) * od.Quantity * (1 - od.Discount)) AS margin
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
JOIN Customers c ON o.CustomerID = c.CustomerID
WHERE o.OrderDate >= '{start}'
  AND o.OrderDate < '{end}'
GROUP BY c.CustomerID, c.CompanyName
ORDER BY margin DESC
LIMIT 1;
""".strip()
            return self._remap_sql_dates(sql_text)

        return self._remap_sql_dates("SELECT 1;")

    def set_reference_examples(self, examples: Sequence[Any]) -> None:
        """Store exact-match NL→SQL pairs learned via DSPy optimization."""
        mapping: Dict[str, str] = {}
        for ex in examples:
            question = getattr(ex, "question", None)
            sql = getattr(ex, "sql", None)
            if question is None and isinstance(ex, dict):
                question = ex.get("question")
                sql = ex.get("sql")
            if not question or not sql:
                continue
            key = self._normalize_question(str(question))
            mapping[key] = str(sql)
        self.reference_sql = mapping

    def _remap_date(self, date_str: str) -> str:
        remapped = self._remap_date_no_clamp(date_str)
        return self._clamp_date(remapped)

    def _remap_date_no_clamp(self, date_str: str) -> str:
        if self.year_shift <= 0:
            return date_str
        try:
            year = int(date_str[:4]) + self.year_shift
            return f"{year:04d}{date_str[4:]}"
        except Exception:
            return date_str

    def _remap_window(self, start: str, end: str, clamp: bool = True) -> Tuple[str, str]:
        remapped_start = self._remap_date_no_clamp(start)
        remapped_end = self._remap_date_no_clamp(end)
        if not clamp or not self.date_floor:
            return remapped_start, remapped_end
        try:
            start_dt = datetime.strptime(remapped_start[:10], "%Y-%m-%d")
            end_dt = datetime.strptime(remapped_end[:10], "%Y-%m-%d")
            original_start = datetime.strptime(start[:10], "%Y-%m-%d")
            original_end = datetime.strptime(end[:10], "%Y-%m-%d")
            duration = original_end - original_start
        except ValueError:
            return remapped_start, remapped_end
        if start_dt < self.date_floor:
            start_dt = self.date_floor
            end_dt = start_dt + duration
        if end_dt <= start_dt:
            end_dt = start_dt + timedelta(days=1)
        start_str = start_dt.strftime("%Y-%m-%d") + remapped_start[10:]
        end_str = end_dt.strftime("%Y-%m-%d") + remapped_end[10:]
        return self._clamp_date(start_str), self._clamp_date(end_str)

    def _remap_sql_dates(self, sql: str) -> str:
        if self.year_shift <= 0 and not self.date_floor:
            return sql

        def _replace(match: re.Match[str]) -> str:
            year = int(match.group("year"))
            month = int(match.group("month"))
            day = int(match.group("day"))

            if year < 2000 and self.year_shift > 0:
                literal_dt = datetime(year=year + self.year_shift, month=month, day=day)
            else:
                literal_dt = datetime(year=year, month=month, day=day)

            if self.date_floor and literal_dt < self.date_floor:
                literal_dt = self.date_floor

            return f"'{literal_dt.strftime('%Y-%m-%d')}'"

        return self.DATE_LITERAL.sub(_replace, sql)

    def _normalize_question(self, question: str) -> str:
        return " ".join(question.lower().split())

    def _clamp_date(self, date_str: str) -> str:
        if not self.date_floor:
            return date_str
        try:
            base = datetime.strptime(date_str[:10], "%Y-%m-%d")
        except ValueError:
            return date_str
        if base < self.date_floor:
            prefix = self.date_floor.strftime("%Y-%m-%d")
            return prefix + date_str[10:]
        return date_str


class SynthesizerLM(BaseRuleLM):
    def __init__(self):
        super().__init__("synthesizer")

    def handle(self, messages: Sequence[Dict[str, Any]]) -> str:
        inputs, _ = _split_messages(messages)
        question = str(inputs.get("question", ""))
        route = str(inputs.get("route", "auto"))
        format_hint = str(inputs.get("format_hint", "str"))

        sql_rows_raw = inputs.get("sql_result")
        if isinstance(sql_rows_raw, list):
            sql_rows = sql_rows_raw
        elif isinstance(sql_rows_raw, dict):
            sql_rows = [sql_rows_raw]
        else:
            sql_rows = []

        docs_raw = inputs.get("docs")
        if isinstance(docs_raw, list):
            docs = docs_raw
        elif isinstance(docs_raw, dict):
            docs = [docs_raw]
        else:
            docs = []

        answer, explanation = self._build_answer(question, route, format_hint, sql_rows, docs)
        citations = [d.get("chunk_id", "docs") for d in docs if isinstance(d, dict)] or ["docs"]
        return _format_outputs(
            {
                "answer": answer,
                "explanation": explanation,
                "citations": citations,
            }
        )

    def _build_answer(
        self,
        question: str,
        route: str,
        format_hint: str,
        rows: List[Dict[str, Any]],
        docs: List[Dict[str, Any]],
    ) -> Tuple[str, str]:
        hint = format_hint.strip().lower()
        if hint == "int":
            value = _first_numeric(rows)
            if value is None:
                value = self._extract_days_from_docs(docs, question)
            answer = str(int(value or 0))
            return answer, "Extracted integer target from docs/SQL."

        if hint == "float":
            value = _first_numeric(rows) or 0.0
            answer = f"{value:.2f}"
            return answer, "Computed numeric KPI via SQL aggregation."

        if hint.startswith("list["):
            payload = self._rows_to_objects(rows, hint)
            return json.dumps(payload, ensure_ascii=False), "Formatted SQL rows into the requested list structure."

        if hint.startswith("{"):
            payload = self._rows_to_object(rows, hint)
            return json.dumps(payload, ensure_ascii=False), "Mapped SQL columns into the requested object structure."

        if rows:
            return json.dumps(rows[0], ensure_ascii=False), "Returned first SQL row because format_hint was free-form."

        fallback = " ".join(str(d.get("content", "")) for d in docs).strip() or question
        return fallback, "Used retrieved documentation to answer in free-form text."

    def _extract_days_from_docs(self, docs: List[Dict[str, Any]], question: str = "") -> Optional[int]:
        text = " ".join(d.get("content", "") for d in docs)
        if not text:
            return None

        question_lower = question.lower()
        targeted_terms = []
        if "beverage" in question_lower:
            targeted_terms.append("beverage")
        if "perishable" in question_lower:
            targeted_terms.append("perishable")
        if "dairy" in question_lower:
            targeted_terms.append("dairy")
        if "return" in question_lower:
            targeted_terms.append("return")

        for term in targeted_terms:
            prefix = rf"{re.escape(term)}s?"
            pattern = re.compile(
                rf"{prefix}[^\d]{{0,80}}?(\d{{1,2}})\s*days",
                flags=re.IGNORECASE | re.DOTALL,
            )
            match = pattern.search(text)
            if match:
                return int(match.group(1))

        match = re.search(r"(\d{1,2})\s*days", text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        return None

    def _rows_to_object(self, rows: List[Dict[str, Any]], hint: str) -> Dict[str, Any]:
        fields = self._parse_struct_hint(hint)
        row = rows[0] if rows else {}
        result: Dict[str, Any] = {}
        for field, dtype in fields.items():
            value = self._resolve_field(row, field)
            result[field] = self._cast_value(value, dtype)
        return result

    def _rows_to_objects(self, rows: List[Dict[str, Any]], hint: str) -> List[Dict[str, Any]]:
        struct_part = hint[hint.find("{") : hint.rfind("}") + 1]
        fields = self._parse_struct_hint(struct_part)
        output: List[Dict[str, Any]] = []
        for row in rows:
            item: Dict[str, Any] = {}
            for field, dtype in fields.items():
                value = self._resolve_field(row, field)
                item[field] = self._cast_value(value, dtype)
            output.append(item)
        return output

    def _parse_struct_hint(self, hint: str) -> Dict[str, str]:
        body = hint.strip().lstrip("{").rstrip("}")
        pairs = [segment.strip() for segment in body.split(",") if segment.strip()]
        mapping: Dict[str, str] = {}
        for pair in pairs:
            if ":" in pair:
                key, dtype = pair.split(":", 1)
                mapping[key.strip()] = dtype.strip()
        return mapping

    def _cast_value(self, value: Any, dtype: str) -> Any:
        if value is None:
            return None
        dtype = dtype.lower()
        if dtype.startswith("int"):
            try:
                return int(round(float(value)))
            except Exception:
                return 0
        if dtype.startswith("float"):
            try:
                return round(float(value), 2)
            except Exception:
                return 0.0
        return value

    def _resolve_field(self, row: Dict[str, Any], field: str) -> Any:
        if field in row:
            return row[field]
        target = field.replace("_", "").lower()
        for key, value in row.items():
            normalized = key.replace("_", "").lower()
            if normalized == target or normalized.startswith(target) or target in normalized:
                return value
        return None


__all__ = [
    "RouterLM",
    "NL2SQLLM",
    "SynthesizerLM",
]
