import json
import click
from rich import print
from agent.graph_hybrid import HybridAgentGraph


def _load_json_objects(path: str):
    """Parse consecutive JSON objects even if they span multiple lines."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    decoder = json.JSONDecoder(strict=False)
    idx = 0
    payloads = []

    while True:
        # Skip blank gaps between JSON blobs so raw_decode keeps moving forward.
        while idx < len(raw) and raw[idx].isspace():
            idx += 1
        if idx >= len(raw):
            break

        obj, offset = decoder.raw_decode(raw, idx)
        payloads.append(obj)
        idx = offset

    return payloads


@click.command()
@click.option("--batch", required=True, type=click.Path(exists=True),
              help="Path to sample_questions_hybrid_eval.jsonl")
@click.option("--out", required=True, type=str,
              help="Output path for results JSONL")
@click.option(
    "--mode",
    type=click.Choice(["auto", "sql", "rag"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Execution mode: auto (router decides), sql-only, or rag-only.",
)
def main(batch: str, out: str, mode: str):
    """
    CLI entrypoint for Retail Analytics Copilot (DSPy + LangGraph).
    Runs hybrid agent over a batch of questions and outputs structured results.
    """
    print("Starting Retail Analytics Copilot...")
    agent = HybridAgentGraph(db_path="data/northwind.sqlite", docs_dir="docs")

    results = []

    items = _load_json_objects(batch)
    for item in items:
        qid = item["id"]
        question = item["question"]
        format_hint = item.get("format_hint", "str")

        print(f"\n Processing: {qid} — {question}")
        res = agent.run_question(qid, question, format_hint, mode=mode)
        results.append(res)

    # Save the structured answers so downstream analysis can pick them up.
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            json.dump({
                "id": r["id"],
                "final_answer": r["final_answer"],
                "sql": r["sql"],
                "confidence": r["confidence"],
                "explanation": r["explanation"],
                "citations": r["citations"]
            }, f)
            f.write("\n")

    print(f"\n All done! Results saved to {out}")


if __name__ == "__main__":
    main()
