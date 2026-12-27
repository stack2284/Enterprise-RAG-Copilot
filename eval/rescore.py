"""Re-score saved v2 E2E answers against the DuckDB warehouse using the current
numbers_present scorer, without importing or running any model/MLX code.

  python -m eval.rescore [--db PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copilot import config
from eval.run_eval import GOLD, OUT, numbers_present

DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 42
SYSTEMS = (
    ("agent", "Agent (v2)", "e2e_agent_v2.json"),
    ("naive_rag", "Naive RAG (v2)", "e2e_naive_rag_v2.json"),
)
SUBSETS = (
    ("all_answerable", "All answerable"),
    ("doc", "doc"),
    ("sql", "sql"),
    ("hybrid", "hybrid"),
    ("unanswerable", "unanswerable"),
)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(config.ROOT.resolve()))
    except ValueError:
        return path.name


def bootstrap_ci(
    values: list[bool | int], n_boot: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED
) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval by resampling questions."""
    if not values or n_boot <= 0:
        return (0.0, 0.0)
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _subset_rows(rows: list[dict], subset: str) -> list[dict]:
    if subset == "all_answerable":
        return [r for r in rows if r["type"] != "unanswerable"]
    return [r for r in rows if r["type"] == subset]


def _subset_stats(
    old_rows: list[dict], new_rows: list[dict], n_boot: int, seed: int
) -> dict:
    old_vals = [bool(r["correct"]) for r in old_rows if r.get("correct") is not None]
    new_vals = [bool(r["correct"]) for r in new_rows if r.get("correct") is not None]
    n = len(new_vals)
    old_k = sum(old_vals)
    new_k = sum(new_vals)
    lo, hi = bootstrap_ci(new_vals, n_boot=n_boot, seed=seed)
    return {
        "n": n,
        "old_correct": old_k,
        "old_accuracy": round(old_k / len(old_vals), 4) if old_vals else None,
        "new_correct": new_k,
        "new_accuracy": round(new_k / n, 4) if n else None,
        "ci_95": [round(lo, 4), round(hi, 4)],
    }


def rescore_rows(
    rows: list[dict],
    gold_by_id: dict[str, dict],
    con: duckdb.DuckDBPyConnection,
    gold_cache: dict[str, list[tuple]] | None = None,
) -> tuple[list[dict], list[dict]]:
    new_rows: list[dict] = []
    changes: list[dict] = []
    for row in rows:
        new_row = dict(row)
        if row["type"] in ("sql", "hybrid") and not row.get("refused", False):
            qid = row["id"]
            if qid not in gold_by_id:
                raise KeyError(f"Question id {qid!r} not found in golden set")
            if gold_cache is not None and qid in gold_cache:
                gold_rows = gold_cache[qid]
            else:
                gold_rows = con.execute(gold_by_id[qid]["gold_sql"]).fetchall()
                if gold_cache is not None:
                    gold_cache[qid] = gold_rows
            new_row["correct"] = numbers_present(row["answer"], gold_rows)
        if new_row.get("correct") != row.get("correct"):
            changes.append({
                "id": row["id"],
                "type": row["type"],
                "old": row.get("correct"),
                "new": new_row.get("correct"),
            })
        new_rows.append(new_row)
    return new_rows, changes


def rescore(
    db_path: Path | str | None = None,
    golden_path: Path = GOLD,
    system_inputs: dict[str, tuple[str, Path]] | None = None,
    out_path: Path | None = OUT / "e2e_rescored_v2.json",
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict:
    db = Path(db_path) if db_path is not None else config.DB_PATH
    if not db.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found: {db}")

    with Path(golden_path).open(encoding="utf-8") as f:
        gold_by_id = {q["id"]: q for q in (json.loads(line) for line in f if line.strip())}

    inputs = system_inputs or {key: (label, OUT / fname) for key, label, fname in SYSTEMS}
    gold_cache: dict[str, list[tuple]] = {}
    systems_data: dict[str, dict] = {}

    con = duckdb.connect(str(db), read_only=True)
    try:
        for sys_key, (label, path) in inputs.items():
            saved = json.loads(Path(path).read_text(encoding="utf-8"))
            old_rows = saved["rows"]
            new_rows, changes = rescore_rows(old_rows, gold_by_id, con, gold_cache=gold_cache)
            metrics: dict[str, dict] = {}
            for sub_key, _ in SUBSETS:
                old_sub = _subset_rows(old_rows, sub_key)
                new_sub = _subset_rows(new_rows, sub_key)
                if new_sub:
                    metrics[sub_key] = _subset_stats(old_sub, new_sub, n_boot=n_boot, seed=seed)
            systems_data[sys_key] = {
                "label": label,
                "source": _rel(Path(path)),
                "n": len(new_rows),
                "metrics": metrics,
                "changed_ids": [c["id"] for c in changes],
                "changes": changes,
                "rows": new_rows,
            }
    finally:
        con.close()

    result = {
        "bootstrap_samples": n_boot,
        "bootstrap_seed": seed,
        "systems": systems_data,
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result


def format_markdown_table(systems_data: dict[str, dict], n_boot: int = DEFAULT_BOOTSTRAP) -> str:
    lines = [
        f"| System | Question type | N | Earlier, too lenient scorer | Re-scored | 95% bootstrap CI (B={n_boot:,}) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for sys_obj in systems_data.values():
        label = sys_obj["label"]
        for sub_key, sub_label in SUBSETS:
            m = sys_obj["metrics"].get(sub_key)
            if not m or m["n"] == 0:
                continue
            n = m["n"]
            old_acc = f"{m['old_accuracy'] * 100:.1f}%" if m["old_accuracy"] is not None else "n/a"
            new_acc = f"{m['new_accuracy'] * 100:.1f}%" if m["new_accuracy"] is not None else "n/a"
            lo, hi = m["ci_95"]
            lines.append(
                f"| {label} | {sub_label} | {n} | {m['old_correct']}/{n} ({old_acc}) "
                f"| {m['new_correct']}/{n} ({new_acc}) | [{lo * 100:.1f}%, {hi * 100:.1f}%] |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Re-score saved v2 E2E answers against DuckDB with the current numbers_present scorer."
    )
    parser.add_argument("--db", type=Path, default=None, help="Path to DuckDB warehouse (default: copilot.config.DB_PATH)")
    parser.add_argument("--golden", type=Path, default=GOLD, help="Path to golden.jsonl")
    parser.add_argument("--agent", type=Path, default=OUT / "e2e_agent_v2.json", help="Saved agent results JSON")
    parser.add_argument("--naive", type=Path, default=OUT / "e2e_naive_rag_v2.json", help="Saved naive RAG results JSON")
    parser.add_argument("--out", type=Path, default=OUT / "e2e_rescored_v2.json", help="Output JSON path")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP, help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Bootstrap RNG seed (default: 42)")
    args = parser.parse_args(argv)

    result = rescore(
        db_path=args.db,
        golden_path=args.golden,
        system_inputs={
            "agent": ("Agent (v2)", args.agent),
            "naive_rag": ("Naive RAG (v2)", args.naive),
        },
        out_path=args.out,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    print(format_markdown_table(result["systems"], n_boot=args.bootstrap))
    print()
    for sys_obj in result["systems"].values():
        changes = sys_obj["changes"]
        if changes:
            items = ", ".join(f"{c['id']} ({c['old']}->{c['new']})" for c in changes)
            print(f"{sys_obj['label']} changed ({len(changes)}): {items}")
        else:
            print(f"{sys_obj['label']} changed (0): none")


if __name__ == "__main__":
    main()
