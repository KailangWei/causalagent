import json

import pandas as pd

from causalagent.cli import main
from conftest import TRUE_EDGES


def test_graph_command(tmp_path, df, capsys):
    data = tmp_path / "obs.csv"
    df.to_csv(data, index=False)
    g1, g2 = tmp_path / "expert.txt", tmp_path / "llm.txt"
    g1.write_text(TRUE_EDGES)
    g2.write_text("Z -> T\nT -> M\nM -> Y\nW -> Y\n")
    out = tmp_path / "report.json"
    rc = main(
        [
            "graph",
            "--data",
            str(data),
            "--treatment",
            "T",
            "--outcome",
            "Y",
            "--candidate",
            str(g1),
            "--candidate",
            str(g2),
            "--json",
            str(out),
        ]
    )
    assert rc == 0
    rep = json.loads(out.read_text())
    assert rep["decision_label"] == "act" and [p["name"] for p in rep["plans"]] == ["expert", "llm"]
    assert "CausalAgent result" in capsys.readouterr().out


def test_tabular_command(tmp_path):
    import numpy as np

    rng = np.random.default_rng(0)
    n = 1500
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
    y = 2 * t + x + rng.normal(size=n)
    data = tmp_path / "d.csv"
    pd.DataFrame(dict(t=t, y=y, x=x, lag=x + rng.normal(size=n))).to_csv(data, index=False)
    plans = tmp_path / "plans.json"
    plans.write_text(
        json.dumps(
            {
                "plans": [{"covariates": ["x", "lag"], "estimator": "AIPW"}],
                "reference_covariates": ["x", "lag"],
            }
        )
    )
    rc = main(
        [
            "tabular",
            "--data",
            str(data),
            "--treatment",
            "t",
            "--outcome",
            "y",
            "--plans",
            str(plans),
            "--negative-control",
            "lag=lag",
        ]
    )
    assert rc == 0
