"""Rebuild the offline comparison from binary predictions and original TSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_all import load_data, macro, yazim_hatasi_ekle

ROWS = (660, 625, 1199, 1041, 1489, 628)
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--baseline", type=Path, default=Path("outputs"))
    parser.add_argument("--bert", type=Path, default=Path("reference"))
    args = parser.parse_args()
    texts, gold, names = load_data(args.data_dir)[4:]
    base = np.load(args.baseline / "baseline_demo.npz")
    np.testing.assert_array_equal(base["gold"], gold)
    np.testing.assert_array_equal(base["labels"], names)

    def labels(row):
        return [names[i] for i in np.flatnonzero(row)]

    rows = []
    for i in ROWS:
        typo = yazim_hatasi_ekle(texts[i], seed=i)[0]
        assert typo != texts[i]
        rows.append(
            {
                "id": i,
                "text": [texts[i], typo],
                "gold": labels(gold[i]),
                "base": [labels(base[k][i]) for k in ("clean", "typo")],
                "bert": [],
            }
        )
    table = pd.read_csv(args.bert / "primary_results.csv").set_index("train_seed")
    for s in range(3):
        with np.load(args.bert / f"preds_seed{s}.npz") as data:
            pair = [data["clean"], data["(0.1, 0)"]]
            for y, key in zip(pair, ["clean_macro_f1", "typo_macro_f1"]):
                np.testing.assert_allclose(macro(gold, y), table.loc[s, key], atol=1e-6)
            for row in rows:
                row["bert"].append(
                    {
                        "threshold": float(table.loc[s, "dev_threshold"]),
                        "pred": [labels(y[row["id"]]) for y in pair],
                    }
                )
    payload = json.dumps(
        {
            "rows": rows,
            "threshold": json.loads(
                (args.baseline / "baseline_results.json").read_text()
            )["threshold"],
        },
        ensure_ascii=False,
    ).replace("<", r"\u003c")
    template = (ROOT / "demo.template.html").read_text()
    (ROOT / "demo.html").write_text(
        template.replace("/*DATA*/", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
