"""Text-to-SQL agent over the DuckDB warehouse: generate, validate (read-only), execute,
and on a database error feed the error back to the model and retry."""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from . import config, llm
from .structured import SCHEMA_DOC

MAX_ATTEMPTS = 3
ROW_LIMIT = 50
ALLOWED_TABLES = frozenset({"financials", "online_retail"})
FORBIDDEN = re.compile(
    r"^(?:insert|update|delete|drop|create|alter|attach|detach|copy|export|import|"
    r"install|load|pragma|set|reset|call|replace|truncate|merge|vacuum|checkpoint|"
    r"use|grant|revoke|execute|prepare|deallocate|show|describe|summarize|table|"
    r"explain|analyze|pivot|unpivot)$",
    re.I,
)
FORBIDDEN_EXTERNAL = re.compile(
    r"^(?:read_[a-z0-9_]+|parquet_[a-z0-9_]+|glob|sniff_csv|iceberg_scan|delta_scan|"
    r"sqlite_scan|postgres_scan|mysql_scan|duckdb_[a-z0-9_]+|pragma_[a-z0-9_]+|"
    r"information_schema|pg_catalog|sqlite_master|sqlite_temp_master|"
    r"current_setting|current_catalog|current_database|current_schema|current_schemas|getenv)$",
    re.I,
)
_DOLLAR_QUOTE = re.compile(r"\$[A-Za-z_]*\$")
_CLAUSE_STOP = frozenset({
    "where", "group", "having", "qualify", "window", "order", "limit", "offset",
    "fetch", "union", "intersect", "except", "select", "returning", "for", "into",
    "values",
})
_JOIN_MODIFIERS = frozenset({
    "inner", "left", "right", "full", "outer", "cross", "natural", "semi", "anti",
    "asof", "positional",
})
_JOIN_KEYWORDS = _JOIN_MODIFIERS | frozenset({"join"})
_FROM_EXPR_FUNCS = frozenset({"extract", "trim", "substring", "overlay"})
_DESC_BLOCK_PREV = frozenset({"union", "intersect", "except", "all", "distinct"})

SYSTEM = f"""You translate questions into one DuckDB SQL query.
{SCHEMA_DOC}
Rules: write a single SELECT (or WITH ... SELECT). Use only the columns above. Return the columns that
answer the question (include ticker/fiscal_year when comparing companies or years). For ratios and
growth, compute them in SQL. Exclude cancellations for online retail sales unless asked.
Reply with JSON only: {{"sql": "..."}}

Examples:
Q: What was Best Buy's operating income in fiscal 2023?
{{"sql": "SELECT ticker, fiscal_year, operating_income FROM financials WHERE ticker='BBY' AND fiscal_year=2023"}}
Q: Which company had the most cash at the end of fiscal 2024?
{{"sql": "SELECT ticker, cash FROM financials WHERE fiscal_year=2024 ORDER BY cash DESC LIMIT 1"}}
Q: In the online retail data, how many units of products were sold to Germany in 2010?
{{"sql": "SELECT sum(quantity) AS units FROM online_retail WHERE country='Germany' AND NOT is_cancellation AND year(invoice_date)=2010"}}
"""


@dataclass
class SQLResult:
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    attempts: int = 0
    tokens: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None and self.sql is not None


def _is_word(tok: tuple[str, str], *words: str) -> bool:
    return tok[0] == "WORD" and tok[1].lower() in words


def _tokenize(sql: str) -> tuple[list[tuple[str, str]] | None, str | None]:
    tokens: list[tuple[str, str]] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if sql[i:i + 2] in ("--", "/*", "*/"):
            return None, "SQL comments are not allowed"
        if ch == "'":
            if (
                tokens
                and tokens[-1][0] == "WORD"
                and tokens[-1][1].lower() == "e"
                and i > 0
                and sql[i - 1].lower() == "e"
            ):
                return None, "unsupported quote syntax"
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if sql[i] == "\\" and i + 1 < n and sql[i + 1] == "'":
                    return None, "unsupported quote syntax"
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(sql[i])
                    i += 1
            if not closed:
                return None, "unterminated string literal"
            tokens.append(("SQUOTE", "".join(buf)))
            continue
        if ch == '"':
            i += 1
            buf = []
            closed = False
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(sql[i])
                    i += 1
            if not closed:
                return None, "unterminated quoted identifier"
            tokens.append(("DQUOTE", "".join(buf)))
            continue
        if ch == "`" or _DOLLAR_QUOTE.match(sql, i):
            return None, "unsupported quote syntax"
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            tokens.append(("WORD", sql[i:j]))
            i = j
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            j = i
            if ch != ".":
                while j < n and sql[j].isdigit():
                    j += 1
                if j < n and sql[j] == "." and j + 1 < n and sql[j + 1].isdigit():
                    j += 1
                    while j < n and sql[j].isdigit():
                        j += 1
            else:
                j += 1
                while j < n and sql[j].isdigit():
                    j += 1
            if j < n and sql[j] in "eE":
                k = j + 1
                if k < n and sql[k] in "+-":
                    k += 1
                if k < n and sql[k].isdigit():
                    while k < n and sql[k].isdigit():
                        k += 1
                    j = k
            tokens.append(("NUM", sql[i:j]))
            i = j
            continue
        tokens.append(("PUNCT", ch))
        i += 1
    return tokens, None


def _find_matching_paren(tokens: list[tuple[str, str]], open_idx: int, end: int) -> int | None:
    depth = 0
    for j in range(open_idx, end):
        if tokens[j] == ("PUNCT", "("):
            depth += 1
        elif tokens[j] == ("PUNCT", ")"):
            depth -= 1
            if depth == 0:
                return j
    return None


def _is_join_start(tokens: list[tuple[str, str]], i: int, end: int) -> bool:
    j = i
    while j < end and _is_word(tokens[j], *_JOIN_MODIFIERS):
        j += 1
    return j < end and _is_word(tokens[j], "join")


def _validate_from_clause(
    tokens: list[tuple[str, str]],
    start: int,
    end: int,
    allowed_tables: frozenset[str],
    ctes: frozenset[str],
    require_end: bool,
) -> tuple[int, str | None]:
    i = start
    while True:
        if i < end and _is_word(tokens[i], "lateral"):
            i += 1
        if i >= end:
            return i, "expected table reference in FROM clause"

        tok = tokens[i]
        if tok == ("PUNCT", "("):
            close = _find_matching_paren(tokens, i, end)
            if close is None:
                return i, "unbalanced parentheses"
            inner_start = i + 1
            if inner_start >= close:
                return i, "empty parenthesized table expression"
            if _is_word(tokens[inner_start], "select", "with"):
                err = _validate_query(tokens, inner_start, close, allowed_tables, ctes)
            else:
                _, err = _validate_from_clause(
                    tokens, inner_start, close, allowed_tables, ctes, require_end=True
                )
            if err is not None:
                return i, err
            i = close + 1
        elif tok[0] == "SQUOTE":
            return i, "external file and catalog access are not allowed"
        elif tok[0] in ("WORD", "DQUOTE"):
            if i + 1 < end and tokens[i + 1] == ("PUNCT", "."):
                return i, "schema-qualified table names are not allowed"
            if i + 1 < end and tokens[i + 1] == ("PUNCT", "("):
                return i, "table functions are not allowed"
            if tok[1].lower() not in allowed_tables and tok[1].lower() not in ctes:
                return i, f"table {tok[1]!r} is not allowed"
            i += 1
        else:
            return i, "invalid table reference in FROM clause"

        # Optional table alias: [AS] ident [(col1, col2, ...)]
        if i < end and _is_word(tokens[i], "as"):
            i += 1
            if i >= end or tokens[i][0] not in ("WORD", "DQUOTE"):
                return i, "invalid table alias"
            i += 1
            if i < end and tokens[i] == ("PUNCT", "("):
                close = _find_matching_paren(tokens, i, end)
                if close is None:
                    return i, "unbalanced parentheses"
                err = _validate_body(tokens, i + 1, close, allowed_tables, ctes)
                if err is not None:
                    return i, err
                i = close + 1
        elif (
            i < end
            and tokens[i][0] in ("WORD", "DQUOTE")
            and not _is_word(tokens[i], *_CLAUSE_STOP, *_JOIN_KEYWORDS, "on", "using")
        ):
            i += 1
            if i < end and tokens[i] == ("PUNCT", "("):
                close = _find_matching_paren(tokens, i, end)
                if close is None:
                    return i, "unbalanced parentheses"
                err = _validate_body(tokens, i + 1, close, allowed_tables, ctes)
                if err is not None:
                    return i, err
                i = close + 1

        # Optional join condition(s): ON <expr> | USING (...)
        while i < end and _is_word(tokens[i], "on", "using"):
            if _is_word(tokens[i], "using"):
                i += 1
                if i >= end or tokens[i] != ("PUNCT", "("):
                    return i, "invalid USING clause"
                close = _find_matching_paren(tokens, i, end)
                if close is None:
                    return i, "unbalanced parentheses"
                err = _validate_body(tokens, i + 1, close, allowed_tables, ctes)
                if err is not None:
                    return i, err
                i = close + 1
            else:
                i += 1
                expr_start = i
                depth = 0
                while i < end:
                    if tokens[i] == ("PUNCT", "("):
                        depth += 1
                    elif tokens[i] == ("PUNCT", ")"):
                        if depth == 0:
                            break
                        depth -= 1
                    elif depth == 0 and (
                        tokens[i] == ("PUNCT", ",")
                        or _is_word(tokens[i], *_CLAUSE_STOP)
                        or _is_join_start(tokens, i, end)
                    ):
                        break
                    i += 1
                err = _validate_body(tokens, expr_start, i, allowed_tables, ctes)
                if err is not None:
                    return i, err

        if i >= end:
            return i, None
        if tokens[i] == ("PUNCT", ","):
            i += 1
            continue
        if _is_join_start(tokens, i, end):
            while i < end and _is_word(tokens[i], *_JOIN_MODIFIERS):
                i += 1
            i += 1  # consume JOIN
            continue
        if not require_end and _is_word(tokens[i], *_CLAUSE_STOP):
            return i, None
        return i, "unsupported FROM clause syntax"


def _validate_body(
    tokens: list[tuple[str, str]],
    start: int,
    end: int,
    allowed_tables: frozenset[str],
    ctes: frozenset[str],
    allow_func_from: bool = False,
) -> str | None:
    i = start
    while i < end:
        tok = tokens[i]
        if tok == ("PUNCT", "("):
            close = _find_matching_paren(tokens, i, end)
            if close is None:
                return "unbalanced parentheses"
            inner_start = i + 1
            if inner_start < close and _is_word(tokens[inner_start], "select", "with"):
                err = _validate_query(tokens, inner_start, close, allowed_tables, ctes)
            else:
                prev_is_from_func = i > start and _is_word(tokens[i - 1], *_FROM_EXPR_FUNCS)
                err = _validate_body(
                    tokens, inner_start, close, allowed_tables, ctes,
                    allow_func_from=prev_is_from_func,
                )
            if err is not None:
                return err
            i = close + 1
            continue
        if _is_word(tok, "from"):
            is_distinct_from = (
                i >= start + 2
                and _is_word(tokens[i - 1], "distinct")
                and (
                    _is_word(tokens[i - 2], "is")
                    or (i >= start + 3 and _is_word(tokens[i - 2], "not") and _is_word(tokens[i - 3], "is"))
                )
            )
            if allow_func_from or is_distinct_from:
                i += 1
                continue
            next_i, err = _validate_from_clause(
                tokens, i + 1, end, allowed_tables, ctes, require_end=False
            )
            if err is not None:
                return err
            i = next_i
            continue
        i += 1
    return None


def _validate_query(
    tokens: list[tuple[str, str]],
    start: int,
    end: int,
    allowed_tables: frozenset[str],
    ctes: frozenset[str],
) -> str | None:
    if start >= end:
        return "query is empty"
    local_ctes = set(ctes)
    i = start
    has_with = _is_word(tokens[i], "with")
    if has_with:
        i += 1
        recursive = i < end and _is_word(tokens[i], "recursive")
        if recursive:
            i += 1
        while True:
            if i >= end or tokens[i][0] not in ("WORD", "DQUOTE"):
                return "invalid CTE definition"
            cte_name = tokens[i][1].lower()
            i += 1
            if i < end and tokens[i] == ("PUNCT", "("):
                close = _find_matching_paren(tokens, i, end)
                if close is None:
                    return "unbalanced parentheses"
                i = close + 1
            if i >= end or not _is_word(tokens[i], "as"):
                return "invalid CTE definition"
            i += 1
            if i < end and _is_word(tokens[i], "not"):
                i += 1
            if i < end and _is_word(tokens[i], "materialized"):
                i += 1
            if i >= end or tokens[i] != ("PUNCT", "("):
                return "invalid CTE definition"
            close = _find_matching_paren(tokens, i, end)
            if close is None:
                return "unbalanced parentheses"
            cte_scope = frozenset(local_ctes | ({cte_name} if recursive else set()))
            err = _validate_query(tokens, i + 1, close, allowed_tables, cte_scope)
            if err is not None:
                return err
            local_ctes.add(cte_name)
            i = close + 1
            if i < end and tokens[i] == ("PUNCT", ","):
                i += 1
                continue
            break

    if i >= end or not (
        _is_word(tokens[i], "select")
        or (
            has_with
            and tokens[i] == ("PUNCT", "(")
            and i + 1 < end
            and _is_word(tokens[i + 1], "select", "with")
        )
    ):
        return "query must start with SELECT or WITH"

    return _validate_body(tokens, i, end, allowed_tables, frozenset(local_ctes))


def validate(sql: str, allowed_tables: frozenset[str] | set[str] | None = None) -> str | None:
    tokens, err = _tokenize(sql)
    if err is not None:
        return err
    assert tokens is not None
    if tokens and tokens[-1] == ("PUNCT", ";"):
        tokens.pop()
    if not tokens:
        return "query is empty"
    depth = 0
    for idx, (kind, text) in enumerate(tokens):
        if kind == "PUNCT":
            if text == ";":
                return "only one statement is allowed"
            if text == "(":
                depth += 1
            elif text == ")":
                depth -= 1
                if depth < 0:
                    return "unbalanced parentheses"
        elif kind == "WORD":
            low = text.lower()
            if FORBIDDEN.fullmatch(low):
                return "query must be read-only"
            if low == "desc" and idx > 0 and (
                tokens[idx - 1] == ("PUNCT", "(")
                or _is_word(tokens[idx - 1], *_DESC_BLOCK_PREV)
            ):
                return "query must be read-only"
            if FORBIDDEN_EXTERNAL.fullmatch(low):
                return "external file and catalog access are not allowed"
        elif kind == "DQUOTE":
            if FORBIDDEN_EXTERNAL.fullmatch(text.lower()):
                return "external file and catalog access are not allowed"
    if depth != 0:
        return "unbalanced parentheses"
    if not _is_word(tokens[0], "select", "with"):
        return "query must start with SELECT or WITH"
    tables = ALLOWED_TABLES if allowed_tables is None else frozenset(t.lower() for t in allowed_tables)
    return _validate_query(tokens, 0, len(tokens), tables, frozenset())


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_lit(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def connect(allowed_tickers: list[str] | None = None,
            db_path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    path = Path(db_path) if db_path is not None else config.DB_PATH
    con = duckdb.connect(":memory:")
    try:
        src = f"_src_{secrets.token_hex(8)}"
        con.execute(f"ATTACH {_quote_lit(str(path))} AS {src} (READ_ONLY)")
        tables = [
            r[0] for r in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_catalog = ? AND table_schema = 'main'",
                [src],
            ).fetchall()
        ]
        for table in tables:
            qt = _quote_ident(table)
            cols = {
                r[0] for r in con.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_catalog = ? AND table_schema = 'main' AND table_name = ?",
                    [src, table],
                ).fetchall()
            }
            if allowed_tickers is not None and "ticker" in cols:
                if allowed_tickers:
                    in_list = ", ".join(_quote_lit(t) for t in allowed_tickers)
                    where = f" WHERE ticker IN ({in_list})"
                else:
                    where = " WHERE FALSE"
                con.execute(f"CREATE TABLE {qt} AS SELECT * FROM {src}.{qt}{where}")
            else:
                con.execute(f"CREATE TABLE {qt} AS SELECT * FROM {src}.{qt}")
        con.execute(f"DETACH {src}")
        for stmt in ("SET allowed_directories = []", "SET allowed_paths = []"):
            try:
                con.execute(stmt)
            except duckdb.Error:
                pass
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        return con
    except Exception:
        con.close()
        raise


def run(question: str, allowed_tickers: list[str] | None = None,
        db_path: Path | str | None = None) -> SQLResult:
    res = SQLResult()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Q: {question}"}]
    con = connect(allowed_tickers=allowed_tickers, db_path=db_path)
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            res.attempts = attempt
            data, out = llm.chat_json(messages, max_tokens=300)
            res.tokens += out.prompt_tokens + out.completion_tokens
            raw_sql = (data or {}).get("sql")
            sql = raw_sql.strip().rstrip(";") if isinstance(raw_sql, str) else ""
            err = "reply was not JSON with a 'sql' field" if not sql else validate(sql)
            if err is None:
                try:
                    cur = con.execute(sql)
                    res.columns = [d[0] for d in cur.description]
                    res.rows = cur.fetchmany(ROW_LIMIT)
                    res.sql, res.error = sql, None
                    return res
                except duckdb.Error as e:
                    err = str(e).split("\n")[0][:300]
            res.sql, res.error = sql or None, err
            messages += [{"role": "assistant", "content": out.text},
                         {"role": "user", "content": f"That failed: {err}\nFix it. Reply with JSON only."}]
        return res
    finally:
        con.close()


def humanize(v) -> str:
    if isinstance(v, float) or isinstance(v, int) and not isinstance(v, bool):
        x = float(v)
        if abs(x) >= 1e9:
            return f"{x:,.0f} ({x/1e9:,.2f} billion)"
        if abs(x) >= 1e6:
            return f"{x:,.0f} ({x/1e6:,.2f} million)"
        if abs(x) < 1 and x != 0:
            return f"{x:.4f} ({x*100:.2f}%)"
        return f"{x:,.2f}" if isinstance(v, float) else f"{v:,}"
    return str(v)


def as_text(r: SQLResult) -> str:
    if not r.ok:
        return f"SQL failed: {r.error}"
    if not r.rows:
        return f"SQL: {r.sql}\nResult: no rows"
    lines = [" | ".join(r.columns)] + [" | ".join(humanize(v) for v in row) for row in r.rows]
    return f"SQL: {r.sql}\nResult:\n" + "\n".join(lines)
