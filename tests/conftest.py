import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def params():
    return {"test_size": 0.2, "random_state": 42,
            "numeric_cols": ["tenure", "MonthlyCharges", "TotalCharges"]}


@pytest.fixture
def raw_df():
    """Mini dataset imitant Telco : cases vides dans TotalCharges, catégories avec espaces."""
    rng = np.random.default_rng(0)
    n = 400
    tenure = rng.integers(0, 73, n)
    tenure[:5] = 0
    monthly = rng.uniform(18, 120, n).round(2)
    total = pd.Series((tenure * monthly).round(2)).astype(str)
    total[tenure == 0] = " "          # comme dans le vrai dataset
    logit = -1.0 + 0.03 * (monthly - 70) - 0.05 * (tenure - 36)
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "customerID": [f"ID-{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "tenure": tenure,
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaymentMethod": rng.choice(["Electronic check", "Credit card (automatic)"], n),
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": np.where(churn, "Yes", "No"),
    })