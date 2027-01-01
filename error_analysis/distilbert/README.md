# DistilBERT error analysis

Same rules as the baseline analysis in `error_analysis/`: comments that a model predicted exactly right on clean text and wrong after typos (p = 0.10, draw 0), sorted into five categories.

```bash
python run_all.py --skip-bert --data-dir data   # creates outputs/baseline_demo.npz
python error_analysis/distilbert/bert_ea.py --data-dir data
```

Uses the saved predictions in `reference/preds_seed{0,1,2}.npz`, so no GPU is needed.

| | Seed 0 | Seed 1 | Seed 2 | Baseline |
|---|---:|---:|---:|---:|
| Exactly right on clean text | 1,710 | 2,053 | 2,074 | 1,626 |
| Wrong after typos | 124 (7.3%) | 154 (7.5%) | 144 (6.9%) | 178 (10.9%) |
| Empty prediction | 0 | 0 | 5 | 45 |
| Shift to neutral | 38 | 49 | 43 | 22 |
| Spurious extra label | 50 | 65 | 58 | 54 |
| Partial loss | 11 | 11 | 9 | 24 |
| Shift to a wrong emotion | 25 | 29 | 29 | 33 |
| Emotion lost / typo in a top-30 keyword | 74 / 65 | 89 / 75 | 86 / 75 | 105 / 93 |

Only 60 of the 154 seed-1 errors are also baseline errors. The DistilBERT categories were assigned by rule and not checked by hand.
