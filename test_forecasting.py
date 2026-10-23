
from datetime import date

from forecasting import forecast_finances


# Six completed months of sample transactions
incomes = []
expenses = []

for month in range(1, 7):
    month_date = f"2026-{month:02d}-15"

    incomes.append({
        "date": month_date,
        "amount": 50000
    })

    expenses.append({
        "date": month_date,
        "amount": 30000
    })


# Add an incomplete current-month transaction.
# The forecasting model must ignore it.
expenses.append({
    "date": "2026-07-10",
    "amount": 900000
})

history, predictions, details = forecast_finances(
    incomes,
    expenses,
    today=date(2026, 7, 15)
)

print("\nHistorical Data")
print(history.to_string(index=False))

print("\nFinancial Forecast")
print(predictions.to_string(index=False))

print("\nModel Details")
print(details)

assert len(history) == 6

assert predictions.iloc[0]["Month"] == "2026-07"
assert predictions.iloc[1]["Month"] == "2026-08"

assert predictions.iloc[0]["Forecast Income"] == 50000
assert predictions.iloc[0]["Forecast Expenses"] == 30000
assert predictions.iloc[0]["Forecast Net"] == 20000

print("\nAll forecasting tests passed!")
