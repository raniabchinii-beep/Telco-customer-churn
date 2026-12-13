"""Préparation des données pour la régression logistique :
nettoyage, encodage, split stratifié, normalisation (fit sur le train seulement)."""
import re
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "Churn"


def load_params(path: str = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["prepare"]


def clean_column_name(name: str) -> str:
    """Remplace les caractères spéciaux dans les noms de colonnes."""
    return re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_")


def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage + encodage. Fonction pure : testable sans fichiers."""
    df = df.drop(columns=["customerID"])
    # TotalCharges : texte -> nombre ; cases vides -> 0 (clients à tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    df.columns = [clean_column_name(c) for c in df.columns]
    return df


def split_and_scale(df: pd.DataFrame, params: dict):
    """Split stratifié, puis normalisation fittée sur le train uniquement."""
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df[TARGET],
    )
    train, test = train.copy(), test.copy()
    num_cols = params["numeric_cols"]
    scaler = StandardScaler()
    train[num_cols] = scaler.fit_transform(train[num_cols])
    test[num_cols] = scaler.transform(test[num_cols])
    return train, test, scaler


def main() -> None:
    params = load_params()
    raw = pd.read_csv(params["raw_path"])
    print(f"Données brutes : {raw.shape}")
    n_missing = int(pd.to_numeric(raw["TotalCharges"], errors="coerce").isna().sum())
    print(f"TotalCharges : {n_missing} valeurs vides remplacées par 0")

    df = clean_and_encode(raw)
    assert df.isna().sum().sum() == 0, "Il reste des valeurs manquantes"
    train, test, scaler = split_and_scale(df, params)

    out = Path(params["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    joblib.dump(scaler, out / "scaler.pkl")

    num_cols = params["numeric_cols"]
    print(f"Train : {train.shape} | Test : {test.shape}")
    print(f"Taux de churn train : {train[TARGET].mean():.3f} | test : {test[TARGET].mean():.3f}")
    print(f"Moyenne des colonnes normalisées (train) : {train[num_cols].mean().round(3).to_dict()}")


if __name__ == "__main__":
    main()