import pytest
from modeling import fit_and_evaluate
from prepare import TARGET, clean_and_encode, split_and_scale

PARAMS = {"C": 1.0, "max_iter": 1000, "solver": "lbfgs", "random_state": 42}


@pytest.fixture
def data(raw_df, params):
    train, test, _ = split_and_scale(clean_and_encode(raw_df), params)
    return (train.drop(columns=[TARGET]), train[TARGET],
            test.drop(columns=[TARGET]), test[TARGET])


def test_metrics_keys_and_ranges(data):
    _, metrics, _, _ = fit_and_evaluate(*data, PARAMS)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= v <= 1 for v in metrics.values())


def test_model_better_than_random(data):
    _, metrics, _, _ = fit_and_evaluate(*data, PARAMS)
    assert metrics["roc_auc"] > 0.6


def test_probabilities_are_valid(data):
    _, _, y_pred, y_proba = fit_and_evaluate(*data, PARAMS)
    assert len(y_proba) == len(data[3]) == len(y_pred)
    assert ((y_proba >= 0) & (y_proba <= 1)).all()


def test_class_imbalance_is_handled(data):
    model, _, _, _ = fit_and_evaluate(*data, PARAMS)
    assert model.class_weight == "balanced"


def test_training_is_reproducible(data):
    _, m1, _, _ = fit_and_evaluate(*data, PARAMS)
    _, m2, _, _ = fit_and_evaluate(*data, PARAMS)
    assert m1 == m2