import os
import re
import sqlite3
from pathlib import Path
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional

class SQLiteTool:
    _SPECIAL_IDENTIFIERS = {
        "Order Details": '"Order Details"',
    }
    """
    Utility class for interacting with the local Northwind SQLite database.
    Provides safe execution, schema inspection, and helper utilities.
    """

    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path
        self._ensure_tmpdir()
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row  # treat query outputs like dicts for friendlier reads
        try:
            self.conn.execute("PRAGMA temp_store=MEMORY;")
        except sqlite3.DatabaseError:
            pass

    def list_tables(self) -> List[str]:
        """Return all tables in the SQLite database."""
        query = "SELECT name FROM sqlite_master WHERE type='table';"
        return [row[0] for row in self.conn.execute(query).fetchall()]

    def get_schema(self, table_name: str) -> List[Tuple[str, str]]:
        """Return [(column_name, type)] for a table."""
        pragma_query = f"PRAGMA table_info('{table_name}');"
        return [(row[1], row[2]) for row in self.conn.execute(pragma_query).fetchall()]

    def run_query(self, sql: str) -> Tuple[pd.DataFrame, str]:
        """
        Safely execute an SQL query and return (DataFrame, error_message).
        Returns an empty DataFrame + error message if the query fails.
        """
        sql = self._sanitize_sql(sql)
        sql = self._quote_problem_identifiers(sql)
        try:
            df = pd.read_sql_query(sql, self.conn)
            return df, ""
        except Exception as e:
            return pd.DataFrame(), str(e)

    def preview_table(self, table: str, n: int = 5) -> pd.DataFrame:
        """Preview first n rows from a table."""
        try:
            return pd.read_sql_query(f"SELECT * FROM {table} LIMIT {n};", self.conn)
        except Exception as e:
            print(f"Error previewing {table}: {e}")
            return pd.DataFrame()

    def order_year_range(self) -> Tuple[Optional[int], Optional[int]]:
        """
        Return (min_year, max_year) based on the first four characters of OrderDate.
        Helps downstream components map canonical 1990s campaign dates onto the
        actual years present in the local SQLite dump.
        """
        query = """
            SELECT
                MIN(CAST(substr(OrderDate, 1, 4) AS INTEGER)),
                MAX(CAST(substr(OrderDate, 1, 4) AS INTEGER))
            FROM Orders;
        """
        row = self.conn.execute(query).fetchone()
        if not row:
            return None, None
        min_year, max_year = row
        return (int(min_year) if min_year is not None else None,
                int(max_year) if max_year is not None else None)

    def order_date_bounds(self) -> Tuple[Optional[str], Optional[str]]:
        """Return (min_date, max_date) in ISO format (YYYY-MM-DD)."""
        query = "SELECT MIN(date(OrderDate)), MAX(date(OrderDate)) FROM Orders;"
        row = self.conn.execute(query).fetchone()
        if not row:
            return None, None
        min_date, max_date = row
        return (min_date, max_date)

    def close(self):
        """Close the database connection."""
        self.conn.close()

    def _quote_problem_identifiers(self, sql: str) -> str:
        """
        Ensure identifiers that require quoting (like table names with spaces)
        are wrapped in double quotes if the caller forgot to.
        """
        for identifier, quoted in self._SPECIAL_IDENTIFIERS.items():
            pattern = re.compile(
                rf'(?<!["\'`\[\w]){re.escape(identifier)}(?!["\'`\]\w])',
                flags=re.IGNORECASE,
            )
            sql = pattern.sub(quoted, sql)
        return sql

    def _sanitize_sql(self, sql: str) -> str:
        """
        Apply lightweight, rule-based rewrites to common LLM mistakes
        before sending queries to SQLite.
        """
        previous = None
        current = sql
        while previous != current:
            previous = current
            current = self._fix_round_projection(current)
            current = self._strip_dual_table(current)
        return current

    def _fix_round_projection(self, sql: str) -> str:
        """
        Some generated queries place the column alias inside ROUND(...) and the
        closing ), precision) AS alias block after the FROM clause, yielding
        invalid SQL. This rewrites `ROUND(expr) AS alias ... ), 2) AS alias`
        into the correct `ROUND(expr, 2) AS alias ...` form.
        """
        upper_sql = sql.upper()
        round_token = "SELECT ROUND("
        token_idx = upper_sql.find(round_token)
        if token_idx == -1:
            return sql

        from_idx = upper_sql.find("\nFROM", token_idx)
        if from_idx == -1:
            from_idx = upper_sql.find(" FROM ", token_idx)
        if from_idx == -1:
            return sql

        select_clause = sql[:from_idx]
        round_segment = select_clause[token_idx:]
        alias_match = re.search(r"\s+AS\s+(\"[^\"]+\"|[A-Za-z_][\w]*)\s*$", round_segment, flags=re.IGNORECASE)
        if not alias_match:
            return sql

        alias = alias_match.group(1)
        select_without_alias = select_clause[:token_idx] + round_segment[:alias_match.start()]

        rest_clause = sql[from_idx:]
        tail_pattern = re.compile(
            r"\),\s*(\d+)\s*\)\s+AS\s+" + re.escape(alias),
            flags=re.IGNORECASE,
        )
        tail_match = tail_pattern.search(rest_clause)
        if not tail_match:
            return sql

        precision = tail_match.group(1)
        rest_clause = rest_clause[:tail_match.start()] + rest_clause[tail_match.end():]

        fixed_select = select_without_alias.rstrip() + f", {precision}) AS {alias}"
        return fixed_select + rest_clause

    def _strip_dual_table(self, sql: str) -> str:
        """
        SQLite allows SELECT of constants without a FROM clause, but some
        generations inject the Oracle-specific dummy table DUAL. Remove it.
        """
        pattern = re.compile(r"\bFROM\s+DUAL\b", flags=re.IGNORECASE)
        if not pattern.search(sql):
            return sql
        return pattern.sub("", sql)

    def _ensure_tmpdir(self) -> None:
        """
        SQLite may need a writable temp directory for ORDER BY / GROUP BY operations.
        Configure SQLITE_TMPDIR to a repo-local path to avoid sandbox issues.
        """
        current = os.environ.get("SQLITE_TMPDIR")
        if current and Path(current).exists():
            return
        tmp_dir = Path("tmp") / "sqlite"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        os.environ["SQLITE_TMPDIR"] = str(tmp_dir.resolve())


if __name__ == "__main__":
    # Quick smoke test to sanity-check connectivity.
    db = SQLiteTool()
    print("Tables:", db.list_tables())
    print("Schema of Orders:", db.get_schema("Orders"))
    df, err = db.run_query("SELECT COUNT(*) FROM Orders;")
    print(df if err == "" else f"Error: {err}")
    db.close()
