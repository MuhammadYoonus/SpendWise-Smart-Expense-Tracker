import json
import sqlite3
from pathlib import Path

import streamlit as st

from database import get_connection


TABLES = {
    "expenses": ("id", "date", "description", "category", "amount"),
    "incomes": ("id", "date", "source", "category", "amount"),
    "monthly_budgets": ("month", "amount"),
    "monthly_plans": ("month", "expected_income", "expected_expenses"),
}

_storage = st.components.v2.component(
    "spendwise_browser_storage",
    js=Path(__file__).with_suffix(".js").read_text(encoding="utf-8"),
)


def export_snapshot():
    with get_connection() as conn:
        records = {
            table: conn.execute(
                f"SELECT {', '.join(columns)} FROM {table} ORDER BY {columns[0]}"
            ).fetchall()
            for table, columns in TABLES.items()
        }
    return json.dumps(records, ensure_ascii=True, separators=(",", ":"))


def restore_snapshot(snapshot):
    records = json.loads(snapshot)
    if not isinstance(records, dict) or records.keys() != TABLES.keys():
        raise ValueError("Invalid SpendWise snapshot.")
    with get_connection() as conn:
        for table, columns in TABLES.items():
            if not isinstance(records[table], list):
                raise ValueError("Invalid SpendWise records.")
            conn.execute(f"DELETE FROM {table}")
            placeholders = ", ".join("?" for _ in columns)
            conn.executemany(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
                records[table],
            )


def sync_browser_storage():
    previous = st.session_state.get("browser_snapshot")
    loaded = "browser_snapshot" in st.session_state
    snapshot = export_snapshot() if loaded else None
    save = loaded and snapshot != st.session_state["browser_database_snapshot"]
    component_state = st.session_state.get("browser_storage", {})
    report = _storage(
        key="browser_storage",
        data={
            "load": not loaded,
            "save": save,
            "previous": previous,
            "snapshot": snapshot,
            "report": component_state.get("report"),
        },
        on_report_change=lambda: None,
    ).report

    if report and report.get("error") == "conflict":
        st.error("Another tab changed your records. Refresh to load them, then retry your last change.")
        st.stop()
    if report and report.get("error"):
        st.error("SpendWise could not access browser storage. Allow site data or free up space, then refresh.")
        st.stop()
    if not loaded:
        if report is None:
            st.info("Loading saved records from this browser…")
            st.stop()
        saved = report["snapshot"]
        if saved is not None:
            try:
                restore_snapshot(saved)
            except (ValueError, TypeError, sqlite3.Error):
                st.error("SpendWise could not read the records saved in this browser.")
                st.stop()
        st.session_state["browser_snapshot"] = saved
        st.session_state["browser_database_snapshot"] = export_snapshot()
    elif save:
        if report is None or report.get("snapshot") != snapshot:
            st.info("Saving records to this browser…")
            st.stop()
        st.session_state["browser_snapshot"] = snapshot
        st.session_state["browser_database_snapshot"] = snapshot
