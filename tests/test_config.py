from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_params_have_required_keys():
    p = yaml.safe_load((ROOT / "params.yaml").read_text())
    for k in ["test_size", "random_state", "raw_path", "output_dir", "numeric_cols"]:
        assert k in p["prepare"]
    for k in ["C", "max_iter", "solver", "random_state"]:
        assert k in p["train"]["logistic_regression"]
    assert 0 < p["prepare"]["test_size"] < 1



def test_dvc_pipeline_has_both_stages():
    d = yaml.safe_load((ROOT / "dvc.yaml").read_text())

    # Vérifier la présence des étapes principales
    expected_stages = {
        "prepare",
        "train",
        "train_random_forest",
        "evaluate",
        "export_champion"
    }

    assert expected_stages.issubset(set(d["stages"]))

    # Vérifier que chaque étape possède une commande
    for stage_name, stage in d["stages"].items():
        assert "cmd" in stage, f"{stage_name} doit avoir une commande"

        # Vérifier qu'une étape possède au moins une sortie,
        # une métrique ou un plot
        assert any(
            key in stage
            for key in ["outs", "metrics", "plots"]
        ), f"{stage_name} doit déclarer une sortie ou des métriques"
