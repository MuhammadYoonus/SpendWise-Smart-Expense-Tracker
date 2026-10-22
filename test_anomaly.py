
import pandas as pd

from anomaly_detection import detect_unusual_expenses

# Example food expenses
amounts = [
    110, 120, 115, 130, 125,
    100, 140, 118, 3500
]

test_data = pd.DataFrame({
    "id": range(1, len(amounts) + 1),
    "date": ["2026-10-22"] * len(amounts),
    "description": [
        f"Food expense {i}"
        for i in range(1, len(amounts) + 1)
    ],
    "category": ["Food"] * len(amounts),
    "amount": amounts
})

result = detect_unusual_expenses(test_data)

print(result[
    ["amount", "is_unusual", "detection_reason"]
].to_string(index=False))

# Check expected behavior
assert result["is_unusual"].sum() == 1
assert result.loc[
    result["amount"] == 3500, "is_unusual"
].all()

print("\nAnomaly detection test passed!")
