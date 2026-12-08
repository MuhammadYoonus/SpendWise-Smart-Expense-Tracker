
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import date
from ml_model import predict_category
from anomaly_detection import detect_unusual_expenses
from finance import render_finance
from browser_storage import sync_browser_storage
from database import get_incomes

from database import (
    MAX_AMOUNT,
    set_session_database,
    init_db,
    add_expense,
    get_expenses,
    update_expense,
    delete_expense,
    set_budget,
    get_budget
)

# ------------------------------------
# APP CONFIGURATION
# ------------------------------------

st.set_page_config(
    page_title="SpendWise | Expense Tracker",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Clear form values after a successful save
if st.session_state.pop("clear_new_expense", False):
    st.session_state.update(
        new_expense_description="",
        new_expense_category="Other",
        new_expense_amount=None,
        new_expense_date=date.today(),
    )
    st.session_state.pop("ml_prediction", None)

CATEGORIES = [
    "Food", "Transport", "Education",
    "Shopping", "Bills", "Health",
    "Entertainment", "Other"
]

st.markdown("""
<style>
.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
}

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(20,40,80,0.04);
}

div[data-testid="stMetricLabel"] {
    color: #64748B;
}

div[data-testid="stMetricValue"] {
    color: #172B4D;
}

.stButton button[kind="primary"] {
    border-radius: 10px;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------
# DATABASE
# ------------------------------------

local_storage = os.environ.get("SPENDWISE_LOCAL_STORAGE") == "1"
if local_storage:
    set_session_database(None)
else:
    if "database_directory" not in st.session_state:
        st.session_state["database_directory"] = TemporaryDirectory(prefix="spendwise-")
    set_session_database(Path(st.session_state["database_directory"].name) / "expenses.db")

init_db()
if not local_storage:
    sync_browser_storage()
    st.caption("Your records are saved in this browser. Clearing site data removes them.")

df = pd.DataFrame(
    get_expenses(),
    columns=[
        "id", "date", "description",
        "category", "amount"
    ]
)

# Include categories already saved by older versions of the app.
expense_categories = CATEGORIES + sorted(set(df["category"]) - set(CATEGORIES))


def open_finance(section):
    st.session_state["main_tabs"] = "💰 Income & Planning"
    st.session_state["finance_tabs"] = section

# ------------------------------------
# SIDEBAR
# ------------------------------------

with st.sidebar:
    st.title("💸 SpendWise")
    st.caption("Personal Finance Manager")
    st.divider()

    st.subheader("🔍 Filters")

    available_months = (
        sorted(
            df["date"].str[:7].unique().tolist(),
            reverse=True
        )
        if not df.empty else []
    )

    selected_month = st.selectbox(
        "Select Month",
        ["All Months"] + available_months
    )

    selected_categories = st.multiselect(
        "Select Categories",
        expense_categories,
        default=expense_categories
    )

    search = st.text_input(
        "Search Transactions",
        placeholder="e.g. Lunch"
    )
    st.caption("Filters apply to expense charts and transaction history. Monthly budgets and income planning use all records.")

    st.divider()
    st.caption("SpendWise v1.1")
    st.caption("Built with Python & Streamlit")

# ------------------------------------
# APPLY FILTERS
# ------------------------------------

filtered = df.copy()

if selected_month != "All Months":
    filtered = filtered[
        filtered["date"].str.startswith(selected_month)
    ]

filtered = filtered[
    filtered["category"].isin(selected_categories)
]

if search:
    filtered = filtered[
        filtered["description"].str.contains(
            search, case=False, regex=False, na=False
        )
    ]

# Analyze the full transaction history
analyzed_df = detect_unusual_expenses(df)

# Show alerts matching the current filters
alerts_df = analyzed_df[
    analyzed_df["is_unusual"]
    & analyzed_df["id"].isin(filtered["id"])
].copy()

# ------------------------------------
# PAGE HEADER
# ------------------------------------

st.title("Financial Dashboard")
st.caption(
    "Manage expenses, analyze spending and control your budget."
)

income_action, plan_action = st.columns(2)
income_action.button(
    "Add Income", on_click=open_finance, args=("➕ Add Income",),
    key="open_add_income", width="stretch"
)
plan_action.button(
    "Set Expectations", on_click=open_finance, args=("🎯 Set Expectations",),
    key="open_expectations", width="stretch"
)

# A stable placeholder prevents notices from moving the navigation on reruns.
notice = st.empty()
if "notice" in st.session_state:
    notice.success(st.session_state.pop("notice"))

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "➕ Add Expense",
    "📋 Transactions",
    "🎯 Budget Manager",
    "💰 Income & Planning"
], key="main_tabs", on_change="rerun")
# ====================================
# DASHBOARD
# ====================================

with tab1:

    total = int(filtered["amount"].sum())
    count = len(filtered)

    average = total / count if count else 0

    current_month = date.today().strftime("%Y-%m")

    monthly_data = df[
        df["date"].str.startswith(current_month)
    ]

    monthly_total = int(monthly_data["amount"].sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Spending",
        f"LKR {total:,}"
    )

    c2.metric(
        "This Month",
        f"LKR {monthly_total:,}"
    )

    c3.metric(
        "Transactions",
        count
    )

    c4.metric(
        "Average Expense",
        f"LKR {average:,.2f}"
    )
    # Income and cash flow for the current month
    current_income = sum(
        int(record["amount"])
        for record in get_incomes()
        if record["date"].startswith(current_month)
    )

    current_net = current_income - monthly_total

    income_col, net_col = st.columns(2)

    income_col.metric(
        "Income This Month",
        f"LKR {current_income:,}"
    )

    net_col.metric(
        "Net Savings This Month",
        f"LKR {current_net:,}"
    )
    # ====================================
    # UNUSUAL SPENDING ALERTS
    # ====================================

    st.divider()

    st.subheader("⚠️ Unusual Spending Alerts")

    has_category_history = (
        not df.empty
        and (df["category"].value_counts() >= 8).any()
    )

    has_ml_history = len(df) >= 50

    if not (has_category_history or has_ml_history):

        st.info(
            "Not enough transaction history yet. "
            "Add at least 8 expenses in one category "
            "to enable statistical detection. "
            "ML detection starts at 50 transactions."
        )

    elif alerts_df.empty:

        st.success(
            "No unusually high expenses detected "
            "within the selected filters."
        )

    else:

        st.warning(
            f"{len(alerts_df)} transaction(s) "
            "may need your attention."
        )

        display_alerts = alerts_df[
            [
                "date",
                "description",
                "category",
                "amount",
                "detection_reason"
            ]
        ].copy()

        display_alerts.columns = [
            "Date",
            "Description",
            "Category",
            "Amount (LKR)",
            "Reason"
        ]

        st.dataframe(
            display_alerts,
            width="stretch",
            hide_index=True
        )

    st.caption(
        "Alerts indicate unusual spending patterns, "
        "not confirmed errors or fraud."
    )

    st.write("")

    if not filtered.empty:

        col1, col2 = st.columns([2, 1])

        # Spending trend
        chart_df = filtered.copy()
        chart_df["date"] = pd.to_datetime(
            chart_df["date"]
        )

        daily = (
            chart_df.groupby("date", as_index=False)["amount"]
            .sum()
            .sort_values("date")
        )

        fig_line = px.line(
            daily,
            x="date",
            y="amount",
            markers=True,
            title="Spending Trend",
            labels={
                "date": "Date",
                "amount": "Amount (LKR)"
            },
            template="plotly_white"
        )

        fig_line.update_traces(
            line_color="#2563EB",
            line_width=3
        )

        col1.plotly_chart(
            fig_line,
            width="stretch"
        )

        # Category chart
        category_df = (
            filtered.groupby(
                "category", as_index=False
            )["amount"].sum()
        )

        fig_pie = px.pie(
            category_df,
            names="category",
            values="amount",
            hole=0.55,
            title="Spending by Category"
        )

        fig_pie.update_layout(
            template="plotly_white"
        )

        col2.plotly_chart(
            fig_pie,
            width="stretch"
        )

        st.subheader("📋 Recent Transactions")

        st.dataframe(
            filtered[
                ["date", "description", "category", "amount"]
            ].head(10),
            width="stretch",
            hide_index=True
        )

    else:
        st.info("No transactions match your filters.")

# ====================================
# ADD EXPENSE + ML CATEGORIZATION
# ====================================

with tab2:
    st.subheader("➕ Add New Expense")

    if "new_expense_category" not in st.session_state:
        st.session_state["new_expense_category"] = "Other"

    st.text_input(
        "Expense Description",
        placeholder="e.g. Pizza for dinner",
        key="new_expense_description"
    )

    description = st.session_state[
        "new_expense_description"
    ].strip()

    # ML category suggestion
    if st.button(
        "✨ Suggest Category with AI",
        key="predict_category_btn"
    ):
        if description:
            predicted_category, score = predict_category(
                description
            )

            if score >= 0.30:
                st.session_state["new_expense_category"] = predicted_category

            st.session_state["ml_prediction"] = (
                description,
                predicted_category,
                score
            )
        else:
            st.warning("Enter an expense description first.")

    # Show latest prediction
    prediction = st.session_state.get("ml_prediction")

    if prediction is not None:
        original_text, suggested, score = prediction

        if original_text == description and score == 0:
            st.warning("No category match found. Choose a category manually.")
        elif original_text == description:
            st.info(
                f"🤖 ML suggestion: {suggested} "
                f"(Model score: {score:.1%})"
            )

            if score < 0.30:
                st.warning(
                    "Low-confidence suggestion. Your selected category "
                    "was kept. Review it before saving."
                )
        else:
            st.caption(
                "Description changed. Click Suggest Category "
                "again to update the prediction."
            )

    st.caption(
        "You can always change the suggested category."
    )

    # Live fields keep entered amounts/dates when requesting a category suggestion.
    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:
            category = st.selectbox(
                "Expense Category",
                CATEGORIES,
                key="new_expense_category"
            )

        with col2:
            amount = st.number_input(
                "Amount (LKR)",
                min_value=1,
                max_value=MAX_AMOUNT,
                value=None,
                step=1,
                key="new_expense_amount"
            )

        expense_date = st.date_input(
            "Transaction Date",
            key="new_expense_date"
        )

        submitted = st.button(
            "💾 Save Expense",
            type="primary", key="save_new_expense"
        )

        if submitted:
            if not description:
                st.error("Description is required.")
            elif amount is None:
                st.error("Enter an expense amount.")

            else:
                add_expense(
                    expense_date,
                    description,
                    category,
                    amount
                )

                st.session_state.notice = (
                    "Expense saved successfully!"
                )

                st.session_state[
                    "clear_new_expense"
                ] = True

                st.rerun()

# ====================================
# TRANSACTION MANAGEMENT
# ====================================

with tab3:

    st.subheader("📋 Transaction History")

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "📥 Download CSV",
        data=filtered.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="expenses.csv",
        mime="text/csv"
    )

    if not filtered.empty:

        st.divider()
        st.subheader("Edit or Delete Transaction")

        expense_id = st.selectbox(
            "Select Transaction",
            filtered["id"].tolist(),
            format_func=lambda x: (
                f"#{x} - " +
                df.loc[
                    df["id"] == x,
                    "description"
                ].iloc[0]
            )
        )

        record = filtered.loc[
            filtered["id"] == expense_id
        ].iloc[0]

        with st.form(f"edit_expense_{expense_id}"):

            edit_description = st.text_input(
                "Description",
                value=record["description"]
            )

            edit_category = st.selectbox(
                "Category",
                expense_categories,
                index=expense_categories.index(record["category"])
            )

            edit_amount = st.number_input(
                "Amount",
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

            confirm_delete = st.checkbox(
                "Confirm deletion"
            )

            c1, c2 = st.columns(2)

            update = c1.form_submit_button(
                "Update Expense"
            )

            delete = c2.form_submit_button(
                "Delete Expense"
            )

            if update:

                if not edit_description.strip():
                    st.error("Description is required.")
                else:
                    update_expense(
                        expense_id,
                        edit_date,
                        edit_description.strip(),
                        edit_category,
                        edit_amount
                    )

                    st.session_state.notice = (
                        "Expense updated successfully!"
                    )

                    st.rerun()

            if delete:

                if confirm_delete:
                    delete_expense(expense_id)

                    st.session_state.notice = (
                        "Expense deleted successfully!"
                    )

                    st.rerun()

                else:
                    st.warning(
                        "Confirm deletion before proceeding."
                    )

# ====================================
# BUDGET MANAGER
# ====================================

with tab4:

    st.subheader("🎯 Monthly Budget Manager")

    budget_date = st.date_input(
        "Budget Month",
        value=date.today()
    )

    month = budget_date.strftime("%Y-%m")

    budget = get_budget(month)

    with st.form(f"budget_form_{month}"):

        budget_amount = st.number_input(
            "Monthly Budget (LKR)",
            min_value=1,
                max_value=MAX_AMOUNT,
            value=int(budget) if budget else 10000,
            step=500
        )

        save = st.form_submit_button(
            "Save Budget",
            type="primary"
        )

        if save:
            set_budget(month, budget_amount)
            st.session_state.notice = f"Budget for {month} saved!"
            st.rerun()

    if budget:

        month_df = df[
            df["date"].str.startswith(month)
        ]

        spent = int(month_df["amount"].sum())
        remaining = budget - spent

        percentage = spent / budget * 100

        a, b, c = st.columns(3)

        a.metric(
            "Monthly Budget",
            f"LKR {budget:,}"
        )

        b.metric(
            "Spent",
            f"LKR {spent:,}"
        )

        c.metric(
            "Remaining",
            f"LKR {remaining:,}"
        )

        st.progress(
            min(spent / budget, 1.0),
            text=f"{percentage:.1f}% of budget used"
        )

        if percentage > 100:
            st.error("⚠️ Monthly budget exceeded!")

        elif percentage == 100:
            st.warning("You have used your full monthly budget.")

        elif percentage >= 80:
            st.warning(
                "⚠️ You have used over 80% of your budget."
            )

        else:
            st.success(
                "✅ Spending is within your budget."
            )

    else:
        st.info("Set a monthly budget to begin tracking.")

# ====================================
# INCOME AND FINANCIAL PLANNING
# ====================================

with tab5:
    render_finance()
