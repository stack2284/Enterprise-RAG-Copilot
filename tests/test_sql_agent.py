"""Offline tests for SQL validation, DuckDB external-access lockdown, and per-role ACL views."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from copilot import config, graph, llm, sql_agent


@pytest.fixture()
def warehouse_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "warehouse.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE financials (
                ticker VARCHAR,
                company VARCHAR,
                fiscal_year INTEGER,
                revenue DOUBLE,
                net_income DOUBLE
            )
            """
        )
        con.executemany(
            "INSERT INTO financials VALUES (?, ?, ?, ?, ?)",
            [
                ("WMT", "Walmart", 2025, 680.0e9, 19.4e9),
                ("TGT", "Target", 2025, 104.8e9, 4.1e9),
                ("HD", "Home Depot", 2025, 164.7e9, 14.8e9),
                ("LOW", "Lowe's", 2025, 86.3e9, 7.0e9),
                ("BBY", "Best Buy", 2025, 41.5e9, 0.9e9),
            ],
        )
        con.execute(
            """
            CREATE TABLE online_retail (
                invoice VARCHAR,
                quantity INTEGER,
                line_revenue DOUBLE,
                country VARCHAR,
                is_cancellation BOOLEAN
            )
            """
        )
        con.executemany(
            "INSERT INTO online_retail VALUES (?, ?, ?, ?, ?)",
            [
                ("500001", 10, 250.0, "EIRE", False),
                ("C500002", -2, -50.0, "United Kingdom", True),
            ],
        )
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT ticker, revenue FROM financials WHERE ticker = 'WMT' AND fiscal_year = 2025",
        "SELECT revenue FROM financials WHERE company = 'Lowe''s';",
        "WITH t AS (SELECT ticker, revenue FROM financials) SELECT * FROM t ORDER BY revenue DESC",
        (
            "SELECT (a.revenue - b.revenue) / b.revenue FROM financials a "
            "JOIN financials b ON a.ticker = b.ticker WHERE a.ticker = 'LOW'"
        ),
        "SELECT sum(line_revenue) FROM online_retail WHERE NOT is_cancellation",
        'SELECT \'"\' AS quote_char, revenue FROM financials WHERE ticker = \'WMT\'',
        "SELECT EXTRACT(YEAR FROM invoice_date) AS yr, sum(line_revenue) FROM online_retail GROUP BY 1 ORDER BY yr DESC",
        "SELECT * FROM financials WHERE ticker IS NOT DISTINCT FROM 'WMT'",
        "SELECT a.ticker FROM financials a, financials b WHERE a.ticker = b.ticker",
        "SELECT count(*) FROM (SELECT country FROM online_retail GROUP BY country HAVING count(*) >= 1000)",
    ],
)
def test_validate_accepts_safe_queries(sql: str) -> None:
    assert sql_agent.validate(sql) is None


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DELETE FROM financials",
        "SELECT 1; DROP TABLE financials",
        'SELECT 1 AS "a\'"; SELECT * FROM duckdb_databases() AS "\'b"',
        'SELECT 1 AS "a\'" UNION SELECT * FROM duckdb_databases() AS "\'b"',
        'SELECT 1 AS "unterminated',
        "SELECT * FROM financials -- comment",
        "SELECT /* ' */ 1; DROP TABLE financials",
        "SELECT * FROM financials /* block comment */",
        r"SELECT '\'' ; DROP TABLE financials",
        "SELECT 'unterminated",
        "SELECT $$DROP TABLE financials$$",
        "SELECT $tag$hello$tag$",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('/tmp/data.parquet')",
        "SELECT * FROM read_json('/tmp/data.json')",
        "SELECT * FROM read_text('/etc/passwd')",
        "SELECT * FROM glob('/*')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM ('/etc/passwd')",
        "SELECT * FROM financials JOIN '/etc/passwd' ON true",
        "SELECT * FROM main.financials",
        'SELECT * FROM "main"."financials"',
        "SELECT * FROM (_src_deadbeef.financials)",
        "SELECT * FROM ((_src_deadbeef.financials))",
        "SELECT * FROM online_retail, _src_deadbeef.financials",
        "SELECT * FROM financials JOIN (_src_deadbeef.financials) ON true",
        "SELECT * FROM financials WHERE EXISTS (SELECT 1 FROM _src_deadbeef.financials)",
        "SELECT * FROM (SHOW DATABASES)",
        "SELECT * FROM (SHOW ALL TABLES)",
        "SELECT * FROM (DESCRIBE financials)",
        "SELECT * FROM (DESC financials)",
        "SELECT * FROM (SUMMARIZE financials)",
        "SELECT * FROM (TABLE financials)",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM duckdb_databases()",
        'SELECT * FROM "duckdb_databases"()',
        "SELECT * FROM unknown_table",
        "PRAGMA database_list",
        "ATTACH '/tmp/other.db' AS other",
        "COPY financials TO '/tmp/out.csv'",
    ],
)
def test_validate_rejects_unsafe_queries(sql: str) -> None:
    assert sql_agent.validate(sql) is not None


def test_connect_blocks_external_file_reads(warehouse_db: Path, tmp_path: Path) -> None:
    secret_csv = tmp_path / "secret.csv"
    secret_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    escaped = str(secret_csv).replace("'", "''")

    con = sql_agent.connect(allowed_tickers=None, db_path=warehouse_db)
    try:
        with pytest.raises(duckdb.Error):
            con.execute(f"SELECT * FROM read_csv('{escaped}')").fetchall()
        with pytest.raises(duckdb.Error):
            con.execute(f"SELECT * FROM '{escaped}'").fetchall()
        with pytest.raises(duckdb.Error):
            con.execute("SET enable_external_access = true")
    finally:
        con.close()


def test_connect_enforces_acl_views(warehouse_db: Path) -> None:
    # Restricted role: home-improvement sees only HD and LOW across aggregates, aliases, and filters.
    con = sql_agent.connect(allowed_tickers=["HD", "LOW"], db_path=warehouse_db)
    try:
        total = con.execute("SELECT SUM(revenue) FROM financials WHERE fiscal_year = 2025").fetchone()[0]
        assert total == pytest.approx(164.7e9 + 86.3e9)

        aliased = con.execute("SELECT ticker AS co, revenue FROM financials ORDER BY co").fetchall()
        assert [r[0] for r in aliased] == ["HD", "LOW"]

        leaked = con.execute("SELECT revenue FROM financials WHERE ticker = 'WMT'").fetchall()
        assert leaked == []

        count = con.execute("SELECT COUNT(*) FROM financials").fetchone()[0]
        assert count == 2

        qualified = con.execute("SELECT ticker FROM main.financials ORDER BY ticker").fetchall()
        assert qualified == [("HD",), ("LOW",)]

        retail_count = con.execute("SELECT COUNT(*) FROM online_retail").fetchone()[0]
        assert retail_count == 2

        # Source database must be detached so catalog inspection cannot expose unfiltered tables.
        dbs = [r[0] for r in con.execute("SELECT * FROM (SHOW DATABASES)").fetchall()]
        assert dbs == ["memory"]
        all_tables = con.execute("SELECT database, name FROM (SHOW ALL TABLES)").fetchall()
        assert all(db == "memory" for db, _ in all_tables)
        assert sorted(name for _, name in all_tables) == ["financials", "online_retail"]
    finally:
        con.close()

    # Empty allow-list sees no rows in financials.
    con_empty = sql_agent.connect(allowed_tickers=[], db_path=warehouse_db)
    try:
        assert con_empty.execute("SELECT COUNT(*) FROM financials").fetchone()[0] == 0
    finally:
        con_empty.close()

    # Unrestricted role sees all 5 rows.
    con_all = sql_agent.connect(allowed_tickers=None, db_path=warehouse_db)
    try:
        assert con_all.execute("SELECT COUNT(*) FROM financials").fetchone()[0] == 5
    finally:
        con_all.close()


def test_graph_run_sql_enforces_acl_on_aggregate_query(
    warehouse_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "DB_PATH", warehouse_db)

    def fake_chat_json(messages: list[dict], max_tokens: int = 300):
        sql = "SELECT SUM(revenue) AS total_rev FROM financials WHERE fiscal_year = 2025"
        return {"sql": sql}, llm.LLMResult(text=f'{{"sql": "{sql}"}}', prompt_tokens=10, completion_tokens=5, seconds=0.01)

    monkeypatch.setattr(llm, "chat_json", fake_chat_json)

    out = graph.run_sql(
        {
            "standalone": "Total revenue in fiscal 2025?",
            "allowed_tickers": ["HD", "LOW"],
            "trace": [],
        }
    )
    res = out["sql"]
    assert res is not None and res.ok
    assert res.columns == ["total_rev"]
    assert res.rows[0][0] == pytest.approx(164.7e9 + 86.3e9)
