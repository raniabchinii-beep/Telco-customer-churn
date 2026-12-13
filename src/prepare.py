"""Étape de préparation : nettoyage, encodage et split train/test."""
import re
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_params(path: str = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["prepare"]


def clean_column_name(name: str) -> str:
    """Remplace les caractères spéciaux (XGBoost refuse certains symboles)."""
    return re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_")


def main() -> None:
    params = load_params()

    # 1. Chargement
    df = pd.read_csv(params["raw_path"])
    print(f"Données brutes : {df.shape}")

    # 2. Suppression de l'identifiant (aucune valeur prédictive)
    df = df.drop(columns=["customerID"])

    # 3. TotalCharges : texte -> nombre. Les cases vides deviennent NaN,
    #    puis 0 (client à tenure = 0 : il n'a encore rien payé).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    print(f"TotalCharges : {n_missing} valeurs vides remplacées par 0")

    # 4. Cible : Yes/No -> 1/0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # 5. Encodage one-hot des variables catégorielles
    #    (fait ici pour que les deux modèles aient exactement les mêmes colonnes)
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    df.columns = [clean_column_name(c) for c in df.columns]

    assert df.isna().sum().sum() == 0, "Il reste des valeurs manquantes"

    # 6. Split train/test stratifié (garde ~26 % de churn des deux côtés)
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["Churn"],
    )

    # 7. Sauvegarde
    out = Path(params["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    print(f"Train : {train.shape} | Test : {test.shape}")
    print(f"Taux de churn train : {train['Churn'].mean():.3f} | test : {test['Churn'].mean():.3f}")


if __name__ == "__main__":
    main()