
import streamlit as st
import pandas as pd
import plotly.express as px
from forecasting import forecast_finances

from datetime import date

from database import (
    MAX_AMOUNT,
    get_expenses,
    add_income,
    get_incomes,
    update_income,
    delete_income,
    save_monthly_plan,
    get_monthly_plans
)


INCOME_CATEGORIES = [
    "Salary",
    "Freelance",
    "Business",
    "Scholarship",
    "Investment",
    "Gift",
    "Other"
]


def monthly_totals(records):
    """Calculate transaction totals by YYYY-MM."""

    totals = {}

    for record in records:
        month = str(record["date"])[:7]
        amount = int(record["amount"])

        totals[month] = totals.get(month, 0) + amount

    return totals


def build_monthly_report(
    incomes, expenses, plans
):
    income_totals = monthly_totals(incomes)
    expense_totals = monthly_totals(expenses)

    plan_lookup = {
        plan["month"]: plan
        for plan in plans
    }

    # Include all months having actual or planned data.
    months = sorted(
        set(income_totals)
        | set(expense_totals)
        | set(plan_lookup)
    )

    rows = []

    for month in months:
        actual_income = income_totals.get(month, 0)
        actual_expenses = expense_totals.get(month, 0)

        plan = plan_lookup.get(month)

        expected_income = (
            int(plan["expected_income"])
            if plan else None
        )

        expected_expenses = (
            int(plan["expected_expenses"])
            if plan else None
        )

        actual_net = actual_income - actual_expenses

        expected_net = (
            expected_income - expected_expenses
            if plan else None
        )

        rows.append({
            "Month": month,
            "Actual Income": actual_income,
            "Expected Income": expected_income,
            "Income Difference": (
                actual_income - expected_income
                if plan else None
            ),
            "Actual Expenses": actual_expenses,
            "Expected Expenses": expected_expenses,
            "Expense Difference": (
                actual_expenses - expected_expenses
                if plan else None
            ),
            "Actual Net": actual_net,
            "Expected Net": expected_net
        })

    report = pd.DataFrame(rows, columns=[
        "Month", "Actual Income", "Expected Income", "Income Difference",
        "Actual Expenses", "Expected Expenses", "Expense Difference",
        "Actual Net", "Expected Net"
    ])
    # Missing plans must be numeric NaN values so charts can handle them.
    for column in report.columns.drop("Month"):
        report[column] = pd.to_numeric(report[column], errors="coerce")
    return report


def render_finance():
    if st.session_state.pop("clear_new_income", False):
        st.session_state.update(
            new_income_source="",
            new_income_category=INCOME_CATEGORIES[0],
            new_income_amount=None,
            new_income_date=date.today(),
        )

    st.header("💰 Income & Financial Planning")

    incomes = get_incomes()
    expenses = get_expenses()
    plans = get_monthly_plans()

    report = build_monthly_report(
        incomes, expenses, plans
    )

    income_totals = monthly_totals(incomes)
    expense_totals = monthly_totals(expenses)

    # -------------------------------------
    # CURRENT MONTH SUMMARY
    # -------------------------------------

    current_month = date.today().strftime("%Y-%m")

    current_income = income_totals.get(
        current_month, 0
    )

    current_expenses = expense_totals.get(
        current_month, 0
    )

    current_net = current_income - current_expenses

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "This Month's Income",
        f"LKR {current_income:,}"
    )

    col2.metric(
        "This Month's Expenses",
        f"LKR {current_expenses:,}"
    )

    col3.metric(
        "This Month's Net",
        f"LKR {current_net:,}"
    )

    st.caption(
        "Net = actual income minus actual expenses. "
        "A negative value means expenses exceed income."
    )

    st.divider()

    overview_tab, add_tab, plan_tab, manage_tab, forecast_tab = st.tabs([
        "📊 Monthly Comparison",
        "➕ Add Income",
        "🎯 Set Expectations",
        "📋 Income History",
        "🔮 Smart Forecasting"
    ])

    # =====================================
    # ALL-MONTH FINANCIAL COMPARISON
    # =====================================

    with overview_tab:
        st.subheader("Monthly Financial Comparison")

        if report.empty:
            st.info(
                "Add income, expenses, or a monthly "
                "plan to see financial comparisons."
            )

        else:
            chart_columns = [
                "Actual Income",
                "Expected Income",
                "Actual Expenses",
                "Expected Expenses"
            ]

            chart_data = report.melt(
                id_vars="Month",
                value_vars=chart_columns,
                var_name="Type",
                value_name="Amount"
            )

            fig = px.bar(
                chart_data,
                x="Month",
                y="Amount",
                color="Type",
                barmode="group",
                title="Expected vs Actual Finances",
                labels={
                    "Amount": "Amount (LKR)"
                }
            )

            fig.update_layout(
                template="plotly_white",
                xaxis_type="category"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.subheader("Net Savings Trend")

            net_data = report.melt(
                id_vars="Month",
                value_vars=["Actual Net", "Expected Net"],
                var_name="Type",
                value_name="Net Amount (LKR)"
            )
            net_fig = px.line(
                net_data,
                x="Month",
                y="Net Amount (LKR)",
                color="Type",
                markers=True,
                labels={
                    "value": "Net Amount (LKR)",
                    "variable": "Type"
                }
            )

            net_fig.update_layout(
                template="plotly_white",
                xaxis_type="category"
            )

            st.plotly_chart(
                net_fig,
                width="stretch"
            )

            st.subheader("All Months — Financial Report")

            st.dataframe(
                report,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "📥 Download Financial Report",
                data=report.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="monthly_financial_report.csv",
                mime="text/csv"
            )

            st.caption(
                "Missing expectations are shown as blank. "
                "Actual amounts are based on recorded "
                "transactions only. Future or incomplete "
                "months may have partial actual totals."
            )

    # =====================================
    # ADD INCOME
    # =====================================

    with add_tab:
        st.subheader("Add Income Transaction")

        with st.form(
            "add_income_form",
            clear_on_submit=False
        ):

            source = st.text_input(
                "Income Source",
                placeholder="e.g. Freelance project", key="new_income_source"
            )

            category = st.selectbox(
                "Income Category",
                INCOME_CATEGORIES, key="new_income_category"
            )

            amount = st.number_input(
                "Received Amount (LKR)",
                min_value=1,
                max_value=MAX_AMOUNT,
                value=None,
                step=1, key="new_income_amount"
            )

            income_date = st.date_input(
                "Date Received",
                key="new_income_date"
            )

            submitted = st.form_submit_button(
                "Save Income",
                type="primary"
            )

            if submitted:
                if not source.strip():
                    st.error("Enter an income source.")
                elif amount is None:
                    st.error("Enter an income amount.")

                else:
                    add_income(
                        income_date,
                        source.strip(),
                        category,
                        amount
                    )

                    st.session_state.notice = (
                        "Income saved successfully!"
                    )
                    st.session_state["clear_new_income"] = True

                    st.rerun()

    # =====================================
    # SET EXPECTED INCOME AND EXPENSES
    # =====================================

    with plan_tab:
        st.subheader("Monthly Financial Expectations")

        plan_date = st.date_input(
            "Select Planning Month",
            value=date.today(),
            key="planning_month_date"
        )

        month = plan_date.strftime("%Y-%m")

        plan_lookup = {
            p["month"]: p
            for p in plans
        }

        saved_plan = plan_lookup.get(month, {})

        with st.container(border=True):

            expected_income = st.number_input(
                "Expected Income (LKR)",
                min_value=0,
                max_value=MAX_AMOUNT,
                value=int(
                    saved_plan.get("expected_income", 0)
                ),
                step=500, key=f"expected_income_{month}"
            )

            expected_expenses = st.number_input(
                "Expected Expenses (LKR)",
                min_value=0,
                max_value=MAX_AMOUNT,
                value=int(
                    saved_plan.get("expected_expenses", 0)
                ),
                step=500, key=f"expected_expenses_{month}"
            )

            expected_net = (
                expected_income - expected_expenses
            )

            st.metric(
                "Expected Net Savings",
                f"LKR {expected_net:,}"
            )

            save = st.button(
                "Save Monthly Plan",
                type="primary", key=f"save_plan_{month}"
            )

            if save:
                save_monthly_plan(
                    month,
                    expected_income,
                    expected_expenses
                )

                st.session_state.notice = (
                    f"Financial plan for {month} saved!"
                )

                st.rerun()

        st.caption(
            "Choose any date in a month to plan "
            "that month. Existing monthly plans "
            "can be updated here."
        )

    # =====================================
    # MANAGE INCOME
    # =====================================

    with manage_tab:
        st.subheader("Income Transaction History")

        if not incomes:
            st.info("No income transactions recorded.")

        else:
            income_df = pd.DataFrame(incomes)

            st.dataframe(
                income_df,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "📥 Export Income CSV",
                data=income_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="income_transactions.csv",
                mime="text/csv"
            )

            st.divider()
            st.subheader("Edit or Delete Income")

            income_lookup = {
                item["id"]: item
                for item in incomes
            }

            selected_id = st.selectbox(
                "Select Income Transaction",
                list(income_lookup),
                format_func=lambda income_id: (
                    f"#{income_id} - "
                    f"{income_lookup[income_id]['source']}"
                )
            )

            record = income_lookup[selected_id]

            with st.form(f"edit_income_{selected_id}"):

                edit_source = st.text_input(
                    "Income Source",
                    value=record["source"]
                )

                saved_category = record["category"]

                category_options = INCOME_CATEGORIES + (
                    [saved_category] if saved_category not in INCOME_CATEGORIES else []
                )
                category_index = category_options.index(saved_category)

                edit_category = st.selectbox(
                    "Category",
                    category_options,
                    index=category_index
                )

                edit_amount = st.number_input(
                    "Amount (LKR)",
                    min_value=1,
                max_value=MAX_AMOUNT,
                    value=int(record["amount"]),
                    step=1
                )

                edit_date = st.date_input(
                    "Date",
                    value=date.fromisoformat(
                        record["date"]
                    )
                )

                confirm = st.checkbox(
                    "Confirm permanent deletion"
                )

                c1, c2 = st.columns(2)

                update = c1.form_submit_button(
                    "Update Income"
                )

                delete = c2.form_submit_button(
                    "Delete Income"
                )

                if update:
                    if edit_source.strip():
                        update_income(
                            selected_id,
                            edit_date,
                            edit_source.strip(),
                            edit_category,
                            edit_amount
                        )

                        st.session_state.notice = (
                            "Income updated!"
                        )

                        st.rerun()

                    else:
                        st.error("Income source is required.")

                if delete:
                    if confirm:
                        delete_income(selected_id)

                        st.session_state.notice = (
                            "Income deleted!"
                        )

                        st.rerun()
                    else:
                        st.warning(
                            "Confirm deletion first."
                        )
   
    # =====================================
    # SMART FINANCIAL FORECASTING
    # =====================================

    with forecast_tab:
        st.subheader("🔮 Smart Financial Forecasting")

        history, predictions, model_details = (
            forecast_finances(incomes, expenses)
        )

        if history.empty:
            st.info(
                "No completed-month financial history found. "
                "Record historical income or expenses to "
                "enable forecasting."
            )

        else:
            if len(history) < 4:
                st.warning(
                    "Forecasts are preliminary because "
                    "fewer than four completed months "
                    "are available."
                )

            missing_months = history[
                (history["Income"] == 0)
                & (history["Expenses"] == 0)
            ]["Month"].tolist()

            if missing_months:
                st.warning(
                    "Months without recorded transactions "
                    "are treated as zero. Check that your "
                    "historical records are complete."
                )

            st.caption(
                "Forecasts use completed months only. "
                "The current month may contain partial "
                "actual transactions that are not included "
                "in model training."
            )

            # ---------------------------------
            # FORECAST TABLE
            # ---------------------------------

            st.markdown("### Forecast Income and Expenses")

            forecast_table = predictions.copy()

            plan_lookup = {
                p["month"]: p for p in plans
            }

            forecast_table["Expected Income"] = (
                forecast_table["Month"].map(
                    lambda m: (
                        plan_lookup[m]["expected_income"]
                        if m in plan_lookup else None
                    )
                )
            )

            forecast_table["Expected Expenses"] = (
                forecast_table["Month"].map(
                    lambda m: (
                        plan_lookup[m]["expected_expenses"]
                        if m in plan_lookup else None
                    )
                )
            )

            st.dataframe(
                forecast_table,
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Expected values are your manually saved "
                "monthly plans. Forecast values come from "
                "historical transactions."
            )

            # ---------------------------------
            # FORECAST CHART
            # ---------------------------------

            chart_data = forecast_table.melt(
                id_vars="Month",
                value_vars=[
                    "Forecast Income",
                    "Forecast Expenses",
                    "Expected Income",
                    "Expected Expenses"
                ],
                var_name="Type",
                value_name="Amount"
            )

            fig = px.bar(
                chart_data,
                x="Month",
                y="Amount",
                color="Type",
                barmode="group",
                title="Forecast vs Financial Plan",
                labels={
                    "Amount": "Amount (LKR)"
                }
            )

            fig.update_layout(
                template="plotly_white",
                xaxis_type="category"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            # ---------------------------------
            # HISTORICAL TREND
            # ---------------------------------

            st.markdown("### Historical Financial Trend")

            historical_chart = history.tail(12).melt(
                id_vars="Month",
                value_vars=["Income", "Expenses"],
                var_name="Type",
                value_name="Amount"
            )

            trend_fig = px.line(
                historical_chart,
                x="Month",
                y="Amount",
                color="Type",
                markers=True,
                title="Completed-Month Financial History"
            )

            trend_fig.update_layout(
                template="plotly_white",
                xaxis_type="category"
            )

            st.plotly_chart(
                trend_fig,
                width="stretch"
            )

            # ---------------------------------
            # MODEL INFORMATION
            # ---------------------------------

            st.markdown("### Forecasting Model Details")

            for name, details in model_details.items():
                st.write(
                    f"**{name}:** {details['method']}"
                )

                if details["mae"] is not None:
                    st.caption(
                        f"Walk-forward MAE: "
                        f"LKR {details['mae']:,.2f}"
                    )
                else:
                    st.caption(
                        "Not enough data for error estimation."
                    )

            st.download_button(
                "📥 Download Forecast CSV",
                data=forecast_table.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="financial_forecast.csv",
                mime="text/csv"
            )

            st.info(
                "Forecasts are estimates, not guarantees. "
                "They should not replace actual income and "
                "expense records or confirmed financial plans."
            )
