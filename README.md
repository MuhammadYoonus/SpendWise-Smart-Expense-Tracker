
# SpendWise — Smart Personal Expense Tracker

SpendWise is a personal finance management application
built with Python, Streamlit, SQLite, and Machine Learning.

## Features

- Expense tracking and transaction management
- Income tracking and monthly financial planning
- SQLite database for local storage
- Interactive financial dashboards
- Monthly budget management
- Expected vs. actual financial comparisons
- Automatic expense categorization using ML
- Unusual spending detection
- Two-month income, expense, and net forecasts from completed months, with comparisons against saved financial plans
- CSV export

## Technologies

- Python
- Streamlit
- SQLite
- pandas and NumPy
- Plotly
- scikit-learn

## Run Locally

Use Python 3.12. From the repository folder in Antigravity or another PowerShell terminal, run the following commands. Replace `python` on the first line with the full path to your Python 3.12 executable if your default interpreter is a different version.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:SPENDWISE_LOCAL_STORAGE = "1"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. This local-only mode saves data in `expenses.db` in the repository folder.

## Run the Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

The suite covers tracker workflows, unusual spending detection, and forecasting.

## Deploy a Portfolio Demo

1. In Streamlit Community Cloud, deploy from `MuhammadYoonus/SpendWise-Smart-Expense-Tracker`, branch `main`, with `app.py` as the entry point.
2. Select Python 3.12 in Advanced settings.
3. Leave `SPENDWISE_LOCAL_STORAGE` unset on the hosted app. Each browser session starts with a separate, empty SQLite database. Demo data stays available during that session and is lost when it ends, including after a page reload that starts a new session.

Use fictional data in the hosted demo. Persistent accounts across devices would require authentication and storage scoped to each account.

[Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Streamlit storage documentation](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data)
