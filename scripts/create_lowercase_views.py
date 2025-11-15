#!/usr/bin/env python3
"""Create lowercase compatibility views for the Northwind SQLite database."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Iterable, Tuple


VIEW_DEFINITIONS: Tuple[Tuple[str, str], ...] = (
    ("orders", "CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;"),
    (
        "order_items",
        'CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";',
    ),
    ("products", "CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;"),
    ("customers", "CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create lowercase compatibility views in the SQLite database."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data") / "northwind.sqlite",
        help="Path to the SQLite database file (default: data/northwind.sqlite).",
    )
    return parser.parse_args()


def create_views(db_path: Path, view_definitions: Iterable[Tuple[str, str]]) -> None:
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            for view_name, ddl in view_definitions:
                conn.execute(ddl)
                print(f"Ensured view '{view_name}' exists.")
    finally:
        conn.close()


def main() -> None:
    args = parse_args()
    try:
        create_views(args.db, VIEW_DEFINITIONS)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
