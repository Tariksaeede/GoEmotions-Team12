"""Check an independent CPU rerun against the team's saved results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_all import macro


def main():
    out = Path("outputs")
    ref = Path("reference")
    scores = json.loads((ref / "baseline_results.json").read_text())
    recorded = json.loads((out / "baseline_results.json").read_text())
    for key, expected in scores.items():
        np.testing.assert_allclose(recorded[key], expected, atol=1e-6)
    base = np.load(out / "baseline_demo.npz")
    y = base["gold"]
    correct = (y == base["clean"]).all(axis=1)
    after = (y == base["typo"]).all(axis=1)
    errors = pd.read_csv("error_analysis/error_analysis_all_errors.csv")
    np.testing.assert_array_equal(np.flatnonzero(correct & ~after), sorted(errors.idx))
    np.testing.assert_array_equal([correct.sum(), (~correct & after).sum()], [1626, 97])
    draws = pd.read_csv(out / "baseline_typo_draws.csv").set_index(["rate", "draw"])
    primary = pd.read_csv(ref / "primary_results.csv").set_index("train_seed")
    comparisons = pd.read_csv(ref / "final_ablation_bootstrap.csv")
    assert len(comparisons.drop_duplicates(["train_seed", "rate", "draw"])) == 27
    for seed in range(3):
        with np.load(ref / f"preds_seed{seed}.npz") as predictions:
            clean = macro(y, predictions["clean"])
            np.testing.assert_allclose(
                clean, primary.loc[seed, "clean_macro_f1"], atol=1e-6
            )
            for row in comparisons[comparisons.train_seed == seed].itertuples():
                key = (row.rate, row.draw)
                typo = macro(y, predictions[str(key)])
                drop = 100 * (clean - typo)
                advantage = draws.loc[key, "drop_pts"] - drop
                np.testing.assert_allclose(
                    [drop, advantage], [row.trans_drop, row.advantage], atol=0.0001
                )
                if key == (0.1, 0):
                    np.testing.assert_allclose(
                        typo, primary.loc[seed, "typo_macro_f1"], atol=1e-6
                    )
    print("Verified CPU scores, 178 error rows, three primary runs and 27 comparisons.")


if __name__ == "__main__":
    main()
