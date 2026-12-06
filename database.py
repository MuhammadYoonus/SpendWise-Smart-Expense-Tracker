
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date as calendar_date
from decimal import Decimal, InvalidOperation

DB_PATH = Path(__file__).parent / "expenses.db"
_session_db_path = ContextVar("session_db_path", default=None)
MAX_AMOUNT = 2**53 - 1


def _amount(value, allow_zero=False):
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("Amount must be a whole number of LKR.") from None
    minimum = 0 if allow_zero else 1
    if not amount.is_finite() or amount != amount.to_integral_value() or not minimum <= amount <= MAX_AMOUNT:
        raise ValueError(f"Amount must be a whole number between {minimum} and {MAX_AMOUNT:,} LKR.")
    return int(amount)


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} is required.")
    return value.strip()


def _date(value):
    text = str(value)
    try:
        parsed = calendar_date.fromisoformat(text)
    except (TypeError, ValueError):
        raise ValueError("Date must be a valid YYYY-MM-DD date.") from None
    if text != parsed.isoformat():
        raise ValueError("Date must use YYYY-MM-DD format.")
    return text


def _month(value):
    text = str(value)
    _date(text + "-01")
    return text


def _transaction(date, description, category, amount):
    return (_date(date), _text(description, "Description or source"),
            _text(category, "Category"), _amount(amount))


def set_session_database(path):
    """Select the database for the current Streamlit script run."""
    _session_db_path.set(path)


@contextmanager
def get_connection():
    conn = sqlite3.connect(_session_db_path.get() or DB_PATH)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                amount INTEGER NOT NULL CHECK(amount > 0)
           )
        """)
        conn.execute("""
             CREATE TABLE IF NOT EXISTS monthly_budgets (
                 month TEXT PRIMARY KEY,
                 amount INTEGER NOT NULL CHECK(amount > 0)
           )
        """)
        
        # Store actual income transactions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                source TEXT NOT NULL,
                category TEXT NOT NULL,
                amount INTEGER NOT NULL CHECK(amount > 0)
            )
        """)

        # Store expected monthly income and expenses
        conn.execute("""
            CREATE TABLE IF NOT EXISTS monthly_plans (
                month TEXT PRIMARY KEY,
                expected_income INTEGER NOT NULL DEFAULT 0
                    CHECK(expected_income >= 0),
                expected_expenses INTEGER NOT NULL DEFAULT 0
                    CHECK(expected_expenses >= 0)
            )
        """)
    


def add_expense(date, description, category, amount):
    values = _transaction(date, description, category, amount)
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO expenses
               (date, description, category, amount)
               VALUES (?, ?, ?, ?)""",
            values
        )


def get_expenses():
    with get_connection() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM expenses ORDER BY date DESC, id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def update_expense(expense_id, date, description, category, amount):
    values = _transaction(date, description, category, amount)
    with get_connection() as conn:
        conn.execute(
            """UPDATE expenses
               SET date=?, description=?, category=?, amount=?
               WHERE id=?""",
            (*values, int(expense_id))
        )


def delete_expense(expense_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM expenses WHERE id=?",
            (expense_id,)
        )

def set_budget(month, amount):
    values = (_month(month), _amount(amount))
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO monthly_budgets (month, amount)
            VALUES (?, ?)
            ON CONFLICT(month)
            DO UPDATE SET amount = excluded.amount
        """, values)


def get_budget(month):
    with get_connection() as conn:
        result = conn.execute(
            "SELECT amount FROM monthly_budgets WHERE month = ?",
            (month,)
        ).fetchone()

        return result[0] if result else None


# ==========================================
# INCOME MANAGEMENT
# ==========================================

def add_income(date, source, category, amount):
    values = _transaction(date, source, category, amount)
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO incomes
            (date, source, category, amount)
            VALUES (?, ?, ?, ?)
        """, values)


def get_incomes():
    with get_connection() as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM incomes
            ORDER BY date DESC, id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def update_income(
    income_id, date, source, category, amount
):
    values = _transaction(date, source, category, amount)
    with get_connection() as conn:
        conn.execute("""
            UPDATE incomes
            SET date = ?,
                source = ?,
                category = ?,
                amount = ?
            WHERE id = ?
        """, (
            *values, int(income_id)
        ))


def delete_income(income_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM incomes WHERE id = ?",
            (income_id,)
        )


# ==========================================
# EXPECTED MONTHLY FINANCES
# ==========================================

def save_monthly_plan(
    month, expected_income, expected_expenses
):
    values = (_month(month), _amount(expected_income, allow_zero=True),
              _amount(expected_expenses, allow_zero=True))
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO monthly_plans
            (month, expected_income, expected_expenses)
            VALUES (?, ?, ?)
            ON CONFLICT(month)
            DO UPDATE SET
                expected_income = excluded.expected_income,
                expected_expenses = excluded.expected_expenses
        """, values)


def get_monthly_plans():
    with get_connection() as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM monthly_plans
            ORDER BY month DESC
        """).fetchall()

        return [dict(row) for row in rows]
   
