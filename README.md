# Retail Analytics Copilot

Local Northwind copilot that answers retail analytics questions by combining
retrieval augmented generation (RAG) over curated markdown docs with SQL over
the bundled SQLite database. Responses are typed, auditable, and cite both DB
tables and doc snippets.

## Project structure
```
retail-analytics-copilot/
├─ agent/
│  ├─ graph_hybrid.py          # LangGraph state machine + repair loop
│  ├─ dspy_signatures.py       # DSPy signatures/modules + optimizer hook
│  ├─ local_lm.py              # Rule-based router/NL→SQL/synth fallbacks
│  ├─ rag/retrieval.py         # TF-IDF retriever over docs/
│  ├─ tools/sqlite_tool.py     # SQLite helper + schema/repair utilities
│  └─ training/sql_examples.py # Tiny NL→SQL train/eval set
├─ data/northwind.sqlite       # Local Northwind database
├─ docs/*.md                   # 1997 marketing/KPI/catalog/policy corpus
├─ run_agent_hybrid.py         # CLI entrypoint (batch JSONL contract)
├─ sample_questions_hybrid_eval.jsonl # Provided 6-question eval batch
├─ outputs_hybrid.jsonl        # Example run results (agent CLI output)
├─ scripts/                    # DSPy optimizer + helper scripts
├─ test_dspy.py                # Smoke tests for rule LMs and graph wiring
└─ requirements.txt            # Python dependencies
```

## What’s inside
- **LangGraph agent** routed pipeline (router → retriever → planner → NL→SQL
  (DSPy) → executor → synthesizer → repair) with JSONL traces per prompt in
  `logs/`.
- **Docs corpus** (`docs/`) spanning the 1997 marketing calendar, KPI formulas,
  catalog snapshot, and policy notes used for doc-grounded answers.
- **SQLite harness** (`agent/tools/sqlite_tool.py`) that inspects schema,
  rewrites common SQL mistakes, and pins SQLite temp artifacts to `tmp/sqlite/`
  so grouped queries run inside the sandbox.
- **Date awareness**: the packaged Northwind DB actually holds orders
  starting in **2012**, so any 1997 marketing queries must be shifted onto the
  earliest available year. The NL→SQL module clamps windows automatically, but
  doc-only answers (see `outputs_hybrid.jsonl`) may reference campaign dates
  (e.g., `Summer Beverages 1997`) that no longer match the DB contents.
- **DSPy optimization**: `NLtoSQLModule` runs BootstrapFewShot on
  `agent/training/sql_examples.py` and only falls back to exemplars when intent
  detection is uncertain.
- **Local Gemma via LM Studio** (see below) so the full stack runs offline.

## LLM backend: Gemma on LM Studio
1. **Download Gemma Instruct** (tested with `gemma-3-4b-it`) inside LM Studio and
   expose it over the local server tab.
2. **Update `.env` or shell** to point DSPy at LM Studio:
   ```bash
   export DSPY_RULE_LMS=off
   export DSPY_LM_TYPE=gemma
   export DSPY_LM_ENDPOINT=http://127.0.0.1:1234/v1
   export DSPY_LM_MODEL=gemma-3-4b-it
   ```
3. **Response format gotcha**: LM Studio’s Gemma endpoint rejects unknown
   response formats. If you accidentally reuse an OpenAI-style
   `response_format={"type": "json_object"}` you will hit
   ```
   litellm.exceptions.BadRequestError: litellm.BadRequestError:
   Lm_studioException - Error code: 400 - {'error': "'response_format.type' must be 'json_schema' or 'text'"}
   ```
   Remove the custom format (let Gemma stream plain text) to fix the issue.

Rule-based fallbacks remain available by keeping `DSPY_RULE_LMS=on`, which is
handy for unit tests or when LM Studio is offline.

## Python environment
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Running the hybrid agent
```bash
PYTHONPATH=. python3 run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl
```

Every question emits a structured trace in `logs/{question_id}.jsonl`. While
inspecting `outputs_hybrid.jsonl`, you will notice:
- Doc-only answers (e.g., `rag_policy_beverages_return_days`) that intentionally
  skip SQL.
- Mixed questions (e.g., `hybrid_aov_winter_1997`) where SQL windows are shifted
  to 2012 data even though the narrative references 1997.
- Non-relevant marketing answers (e.g., `hybrid_revenue_beverages_summer_1997`)
  that cite doc campaigns despite no aligned 1997 data in SQLite; treat these as
  qualitative insights rather than verified metrics.

## DSPy optimizer report
Reproduce the NL→SQL tuning comparison:
```bash
PYTHONPATH=. python3 scripts/dspy_optimizer_report.py
```
Expected on the bundled dataset:
```
rule-based::nl2sql (base): 5/6 (83.3% exact-match)
rule-based::nl2sql (tuned): 6/6 (100.0% exact-match)
```

## Smoke tests
- `PYTHONPATH=. python3 scripts/dspy_optimizer_report.py`
- `PYTHONPATH=. python3 run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl`

## Additional notes
- All SQL answers cite the touched tables plus doc chunks that informed the
  planner; doc-only answers cite the relevant chunks.
- `tmp/sqlite/` is provisioned automatically for SQLite temp storage—remove it
  if you need a clean workspace.
