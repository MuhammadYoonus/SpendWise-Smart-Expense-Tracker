
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def build_history(incomes, expenses, today=None):
    """Build completed-month income and expense totals."""

    current_month = pd.Period(
        today or date.today(), freq="M"
    )

    def aggregate(records):
        totals = {}

        for record in records:
            timestamp = pd.to_datetime(
                record["date"], errors="coerce"
            )

            if pd.isna(timestamp):
                continue

            month = timestamp.to_period("M")

            # Exclude current, incomplete and future months
            if month >= current_month:
                continue

            amount = float(record["amount"])

            if amount <= 0:
                continue

            totals[month] = (
                totals.get(month, 0) + amount
            )

        return totals

    income_totals = aggregate(incomes)
    expense_totals = aggregate(expenses)

    recorded_months = (
        set(income_totals) | set(expense_totals)
    )

    columns = ["Month", "Income", "Expenses"]

    if not recorded_months:
        return (
            pd.DataFrame(columns=columns),
            False,
            False
        )

    months = pd.period_range(
        start=min(recorded_months),
        end=current_month - 1,
        freq="M"
    )

    rows = []

    for month in months:
        rows.append({
            "Month": str(month),
            "Income": income_totals.get(month, 0),
            "Expenses": expense_totals.get(month, 0)
        })

    return (
        pd.DataFrame(rows),
        bool(income_totals),
        bool(expense_totals)
    )


def predict_one(values, method):
    """Predict the next observation."""

    values = np.asarray(values, dtype=float)

    if method == "Linear Regression" and len(values) >= 4:
        X = np.arange(len(values)).reshape(-1, 1)

        model = LinearRegression()
        model.fit(X, values)

        prediction = model.predict(
            np.array([[len(values)]])
        )[0]

    else:
        prediction = np.mean(values[-3:])

    # Income and expenses cannot be negative
    return max(0.0, float(prediction))


def choose_method(values):
    """Select a method using walk-forward MAE."""

    values = np.asarray(values, dtype=float)
    n = len(values)

    if n < 4:
        return "Moving Average", None

    def evaluate(method, start):
        errors = []

        for i in range(start, n):
            predicted = predict_one(
                values[:i], method
            )

            errors.append(
                abs(values[i] - predicted)
            )

        return float(np.mean(errors))

    average_mae = evaluate(
        "Moving Average", start=3
    )

    # Require 6 completed months before comparing
    # the moving average with linear regression.
    if n < 6:
        return "Moving Average", average_mae

    # Compare methods on exactly the same test months
    average_mae = evaluate(
        "Moving Average", start=4
    )

    regression_mae = evaluate(
        "Linear Regression", start=4
    )

    if regression_mae < average_mae:
        return "Linear Regression", regression_mae

    return "Moving Average", average_mae


def forecast_series(values, steps=2):
    """Make recursive forecasts for future months."""

    method, mae = choose_method(values)

    working_values = list(
        np.asarray(values, dtype=float)
    )

    predictions = []

    for _ in range(steps):
        prediction = predict_one(
            working_values, method
        )

        predictions.append(round(prediction))

        # Use the prior prediction for the next horizon
        working_values.append(prediction)

    return predictions, method, mae


def forecast_finances(incomes, expenses, today=None):
    """Forecast income, expenses and net amounts."""

    current_month = pd.Period(
        today or date.today(), freq="M"
    )

    history, has_income, has_expenses = build_history(
        incomes, expenses, today
    )

    if history.empty:
        return history, pd.DataFrame(), {}

    if has_income:
        income_pred, income_method, income_mae = (
            forecast_series(history["Income"].values)
        )
    else:
        income_pred = [None, None]
        income_method = "No income history"
        income_mae = None

    if has_expenses:
        expense_pred, expense_method, expense_mae = (
            forecast_series(history["Expenses"].values)
        )
    else:
        expense_pred = [None, None]
        expense_method = "No expense history"
        expense_mae = None

    rows = []

    for i in range(2):
        income = income_pred[i]
        spending = expense_pred[i]

        net = (
            income - spending
            if income is not None and spending is not None
            else None
        )

        rows.append({
            "Month": str(current_month + i),
            "Forecast Income": income,
            "Forecast Expenses": spending,
            "Forecast Net": net
        })

    forecast = pd.DataFrame(rows)

    details = {
        "Income": {
            "method": income_method,
            "mae": income_mae
        },
        "Expenses": {
            "method": expense_method,
            "mae": expense_mae
        }
    }

    return history, forecast, details
