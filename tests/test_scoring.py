"""Offline tests for numeric grounding and evaluation scorers."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from copilot import graph
from eval import rescore, run_eval


def test_variants_do_not_collapse_nonzero_numbers_to_zero() -> None:
    for value in (3, 9, 42, 2010, 19_494, 450.12, 211_000_000, 0.0312):
        variants = graph._variants(value)
        assert not (variants & {"0", "0.0", "0.00"}), f"{value} unexpectedly mapped to zero: {variants}"

    assert graph._variants(0) == {"0", "0.0", "0.00"}
    assert {"713", "713.2", "713.16"} <= graph._variants(713_163_000_000)
    assert {"0.7", "0.70", "700"} <= graph._variants(700_000_000)
    assert {"33.3", "33.33", "0.33"} <= graph._variants(0.3333)
    assert {"3.1", "3.12", "0.03"} <= graph._variants(0.0312)


def test_unsupported_numbers_catches_fabricated_zeros_and_figures() -> None:
    src_rev = "[SQL] revenue\n713,163,000,000 (713.16 billion)"
    assert graph.unsupported_numbers("Walmart's revenue in fiscal 2026 was $713.2 billion [1, SQL].", src_rev) == []

    # Source has only a year, not zero: a fabricated 0.00 must be flagged.
    assert graph.unsupported_numbers("Net income was $0.00 billion.", "Walmart fiscal 2025 10-K.") == ["0.00"]

    # Source has 0, not 0.42: 0.42 must not match 0 via .0f rounding.
    assert graph.unsupported_numbers("The ratio was 0.42.", "Count was 0.") == ["0.42"]

    # Fabricated figure flagged; multi-label citation ignored.
    assert graph.unsupported_numbers("Capex was $750 million [12, SQL].", "Capex was $650 million.") == ["750"]


def test_result_matches_numeric_and_ratio_boundaries() -> None:
    assert run_eval.result_matches([(0.3333,)], [("HD", 33.33)])
    assert run_eval.result_matches([("WMT",), ("COST",)], [("WMT", 680.0), ("COST", 275.0)])
    assert not run_eval.result_matches([("WMT",), ("COST",)], [("COST", 275.0), ("WMT", 680.0)])
    # Non-ratio integers must not match 100x multiples, nor should ratios match 100x-larger integers.
    assert not run_eval.result_matches([(10,)], [(1000,)])
    assert not run_eval.result_matches([(1000,)], [(10,)])
    assert not run_eval.result_matches([(14,)], [(0.14,)])
    assert not run_eval.result_matches([(3,)], [(0.03,)])


def test_numbers_present_handles_strings_and_rejects_wrong_answers() -> None:
    # Regression for sql-012: wrong company name must not pass when gold_sql returns a string.
    assert not run_eval.numbers_present(
        "The company with the lowest net margin in fiscal 2025 was Bed Bath & Beyond, with 2.23%. [SQL]",
        [("BBY",)],
    )
    assert run_eval.numbers_present(
        "Best Buy had the lowest net margin in fiscal 2025 at 2.23%. [SQL]",
        [("BBY",)],
    )
    assert run_eval.numbers_present("Ticker BBY had the lowest net margin.", [("BBY",)])

    # Common English words "low" and "cost" must not falsely match tickers LOW / COST.
    assert not run_eval.numbers_present("The company with a low margin was Target.", [("LOW",)])
    assert not run_eval.numbers_present("Walmart had a high cost structure.", [("COST",)])
    assert run_eval.numbers_present("Lowe's had the highest growth.", [("LOW",)])
    assert run_eval.numbers_present("Costco ranked second.", [("COST",)])

    # Ranked lists must preserve order.
    ranked = [("WMT",), ("COST",), ("HD",)]
    assert run_eval.numbers_present("1. Walmart, 2. Costco, 3. Home Depot.", ranked)
    assert not run_eval.numbers_present("1. Home Depot, 2. Costco, 3. Walmart.", ranked)

    # Arbitrary string values (country / product description) must be present.
    assert run_eval.numbers_present("The top country was EIRE with $664,431.78 [SQL].", [("EIRE",)])
    assert not run_eval.numbers_present("The filings do not cover online retail.", [("EIRE",)])
    assert run_eval.numbers_present(
        'Top product was "WORLD WAR 2 GLIDERS ASSTD DESIGNS" (110,249 units).',
        [("WORLD WAR 2 GLIDERS ASSTD DESIGNS",)],
    )

    # Year-month strings require both month and year (regression for sql-022).
    assert not run_eval.numbers_present(
        "The month with the highest sales was November, with $2,979,769 [SQL].",
        [("2011-11",)],
    )
    assert run_eval.numbers_present("Highest sales were in November 2011.", [("2011-11",)])
    assert run_eval.numbers_present("Highest sales were in 2011-11.", [("2011-11",)])

    # Wrong numbers and year-only refusals must fail (regressions for sql-018, 019, 021, 023, 024).
    assert not run_eval.numbers_present("The filings do not contain November 2010 retail sales.", [(1_470_272.0,)])
    assert not run_eval.numbers_present("No data is available for 2011 customers.", [(4220,)])
    assert not run_eval.numbers_present("The number of cancellation invoices is 19,494 [SQL].", [(8292,)])
    assert not run_eval.numbers_present("The average order value in 2011 was $20.01 [SQL].", [(450.12,)])
    assert not run_eval.numbers_present(
        "The number of countries that had at least 1000 invoice lines is 9 [SQL].",
        [(14,)],
    )

    # Correct scaled, rounded, multi-row, and negative numbers must pass.
    assert run_eval.numbers_present("Walmart's total revenue was $713.2 billion [1, SQL].", [(713_163_000_000.0,)])
    assert run_eval.numbers_present("Costco's net income was $8,099,000,000, or $8.10 billion. [8]", [(8_099_000_000.0,)])
    assert run_eval.numbers_present("Home Depot's gross margin was 33.3%. [8]", [(0.3333,)])
    assert run_eval.numbers_present("Lowe's revenue changed by 3.12% [SQL].", [(0.0312,)])
    assert run_eval.numbers_present(
        "Target's EPS in fiscal 2024 was $8.86 [SQL], and in fiscal 2025 it was $8.13 [SQL].",
        [(2024, 8.86), (2025, 8.13)],
    )
    assert run_eval.numbers_present(
        "Target's diluted EPS in FY2024 was $8.86 and in FY2025 it was $8.13. [SQL]",
        [(2024, 8.86), (2025, 8.13)],
    )
    assert run_eval.numbers_present("Revenue changed by -3.12%.", [(-0.0312,)])
    # 100x-wrong percentages and unrelated decimals/percentages must not pass.
    assert not run_eval.numbers_present("Lowe's revenue changed by 0.0312% [SQL].", [(0.0312,)])
    assert not run_eval.numbers_present("The share was 0.14 [SQL].", [(14,)])
    assert not run_eval.numbers_present("Revenue grew 3% [SQL].", [(3,)])
    assert not run_eval.numbers_present("Revenue grew 3 percent [SQL].", [(3,)])
    assert not run_eval.numbers_present("Any text", [])


def test_rescore_recomputes_sql_and_hybrid_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "warehouse.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE financials (
                ticker VARCHAR,
                fiscal_year INTEGER,
                revenue DOUBLE,
                net_income DOUBLE,
                share_repurchases DOUBLE
            )
            """
        )
        con.executemany(
            "INSERT INTO financials VALUES (?, ?, ?, ?, ?)",
            [
                ("WMT", 2026, 713_163_000_000.0, 20_000_000_000.0, 0.0),
                ("BBY", 2025, 41_530_000_000.0, 926_000_000.0, 0.0),
                ("LOW", 2025, 86_286_000_000.0, 7_000_000_000.0, 211_000_000.0),
            ],
        )
        con.execute(
            """
            CREATE TABLE online_retail (
                invoice_date TIMESTAMP,
                line_revenue DOUBLE,
                is_cancellation BOOLEAN
            )
            """
        )
        con.executemany(
            "INSERT INTO online_retail VALUES (?, ?, ?)",
            [
                (datetime(2011, 11, 15, 10, 0), 2_979_769.0, False),
                (datetime(2010, 12, 1, 10, 0), 500_000.0, False),
            ],
        )
    finally:
        con.close()

    golden_rows = [
        {"id": "doc-001", "type": "doc", "question": "Doc question"},
        {
            "id": "sql-001",
            "type": "sql",
            "question": "Lowest net margin in 2025?",
            "gold_sql": "SELECT ticker FROM financials WHERE fiscal_year=2025 ORDER BY net_income/revenue ASC LIMIT 1",
        },
        {
            "id": "sql-002",
            "type": "sql",
            "question": "Highest sales month?",
            "gold_sql": "SELECT strftime(date_trunc('month', invoice_date), '%Y-%m') FROM online_retail WHERE NOT is_cancellation GROUP BY 1 ORDER BY sum(line_revenue) DESC LIMIT 1",
        },
        {
            "id": "sql-003",
            "type": "sql",
            "question": "Walmart 2026 revenue?",
            "gold_sql": "SELECT revenue FROM financials WHERE ticker='WMT' AND fiscal_year=2026",
        },
        {
            "id": "hyb-001",
            "type": "hybrid",
            "question": "Lowe's 2025 share repurchases and strategy?",
            "gold_sql": "SELECT share_repurchases FROM financials WHERE ticker='LOW' AND fiscal_year=2025",
        },
        {
            "id": "hyb-002",
            "type": "hybrid",
            "question": "Lowe's 2025 share repurchases (refused case)?",
            "gold_sql": "SELECT share_repurchases FROM financials WHERE ticker='LOW' AND fiscal_year=2025",
        },
        {"id": "una-001", "type": "unanswerable", "question": "Amazon net income?"},
    ]
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text("\n".join(json.dumps(r) for r in golden_rows) + "\n", encoding="utf-8")

    agent_path = tmp_path / "e2e_agent_v2.json"
    agent_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"id": "doc-001", "type": "doc", "answer": "Saved doc.", "refused": False, "correct": False},
                    {"id": "sql-001", "type": "sql", "answer": "Lowest net margin was Bed Bath & Beyond (2.23%). [SQL]", "refused": False, "correct": True},
                    {"id": "sql-002", "type": "sql", "answer": "Highest sales were in November with $2.98 million [SQL].", "refused": False, "correct": True},
                    {"id": "sql-003", "type": "sql", "answer": "Walmart revenue was $713.2 billion [SQL].", "refused": False, "correct": True},
                    {"id": "hyb-001", "type": "hybrid", "answer": "Lowe's spent $1.16 billion on share repurchases.", "refused": False, "correct": True},
                    {"id": "hyb-002", "type": "hybrid", "answer": "I don't have enough information ($211 million).", "refused": True, "correct": False},
                    {"id": "una-001", "type": "unanswerable", "answer": "I don't have enough information.", "refused": True, "correct": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    naive_path = tmp_path / "e2e_naive_rag_v2.json"
    naive_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"id": "doc-001", "type": "doc", "answer": "Saved doc.", "refused": False, "correct": True},
                    {"id": "sql-001", "type": "sql", "answer": "Best Buy had the lowest net margin.", "refused": False, "correct": True},
                    {"id": "sql-002", "type": "sql", "answer": "The context has no monthly sales data.", "refused": False, "correct": True},
                    {"id": "sql-003", "type": "sql", "answer": "Walmart revenue was $538.2 billion.", "refused": False, "correct": False},
                    {"id": "hyb-001", "type": "hybrid", "answer": "Lowe's spent $211 million on share repurchases.", "refused": False, "correct": True},
                    {"id": "hyb-002", "type": "hybrid", "answer": "Lowe's spent $211 million on share repurchases.", "refused": False, "correct": False},
                    {"id": "una-001", "type": "unanswerable", "answer": "Amazon net income is not in context.", "refused": False, "correct": False},
                ]
            }
        ),
        encoding="utf-8",
    )

    orig_agent_bytes = agent_path.read_bytes()
    orig_naive_bytes = naive_path.read_bytes()
    out_path = tmp_path / "e2e_rescored_v2.json"

    rescore.main(
        [
            "--db", str(db_path),
            "--golden", str(golden_path),
            "--agent", str(agent_path),
            "--naive", str(naive_path),
            "--out", str(out_path),
        ]
    )
    stdout = capsys.readouterr().out

    assert "mlx" not in sys.modules
    assert "mlx_lm" not in sys.modules
    assert "sentence_transformers" not in sys.modules
    assert agent_path.read_bytes() == orig_agent_bytes
    assert naive_path.read_bytes() == orig_naive_bytes

    out = json.loads(out_path.read_text(encoding="utf-8"))
    assert out["bootstrap_samples"] == 1000

    agent = out["systems"]["agent"]
    assert agent["changed_ids"] == ["sql-001", "sql-002", "hyb-001"]
    assert {r["id"]: r["correct"] for r in agent["rows"]} == {
        "doc-001": False,
        "sql-001": False,
        "sql-002": False,
        "sql-003": True,
        "hyb-001": False,
        "hyb-002": False,
        "una-001": True,
    }
    assert agent["metrics"]["all_answerable"]["n"] == 6
    assert agent["metrics"]["all_answerable"]["old_correct"] == 4
    assert agent["metrics"]["all_answerable"]["new_correct"] == 1
    assert agent["metrics"]["sql"]["old_correct"] == 3
    assert agent["metrics"]["sql"]["new_correct"] == 1
    assert agent["metrics"]["hybrid"]["old_correct"] == 1
    assert agent["metrics"]["hybrid"]["new_correct"] == 0
    assert agent["metrics"]["doc"]["old_correct"] == 0
    assert agent["metrics"]["doc"]["new_correct"] == 0
    lo, hi = agent["metrics"]["all_answerable"]["ci_95"]
    assert 0.0 <= lo <= agent["metrics"]["all_answerable"]["new_accuracy"] <= hi <= 1.0

    naive = out["systems"]["naive_rag"]
    assert naive["changed_ids"] == ["sql-002", "hyb-002"]
    assert naive["metrics"]["sql"]["old_correct"] == 2
    assert naive["metrics"]["sql"]["new_correct"] == 1
    assert naive["metrics"]["hybrid"]["old_correct"] == 1
    assert naive["metrics"]["hybrid"]["new_correct"] == 2
    assert naive["metrics"]["doc"]["old_correct"] == 1
    assert naive["metrics"]["doc"]["new_correct"] == 1

    repeat = rescore.rescore(
        db_path=db_path,
        golden_path=golden_path,
        system_inputs={"agent": ("Agent (v2)", agent_path), "naive_rag": ("Naive RAG (v2)", naive_path)},
        out_path=None,
    )
    assert repeat["systems"]["agent"]["metrics"] == agent["metrics"]

    assert "| System | Question type | N | Earlier, too lenient scorer | Re-scored | 95% bootstrap CI (B=1,000) |" in stdout
    assert "Agent (v2) changed (3): sql-001 (True->False), sql-002 (True->False), hyb-001 (True->False)" in stdout
    assert "Naive RAG (v2) changed (2): sql-002 (True->False), hyb-002 (False->True)" in stdout
