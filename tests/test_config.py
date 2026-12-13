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
    assert {"prepare", "train"} <= set(d["stages"])
    for st in d["stages"].values():
        assert "cmd" in st and "outs" in st