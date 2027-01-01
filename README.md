# Do typos fool emotion classifiers?

**GoEmotions · Team 12 · CSE 484 / 654 · Gebze Technical University**

Lara Helva, Fatma Özgül Alkan, Rümeysa Kalay, Tarık Saeede

On the primary test, both classifiers lost about **1.5 macro-F1 points**. DistilBERT's average advantage was only **+0.01 points**. All three paired 95% confidence intervals included zero, so the experiment does not establish that either model is more robust.

## Try the demo

Download [demo.html](demo.html) with GitHub’s **Download raw file** button and open it in a browser. Use the arrows to switch among six test comments and the selector to change DistilBERT’s training seed. The file runs offline using saved predictions. It cannot classify new text.

| Test row 660 · seed 0 | Clean | With typo |
|---|---|---|
| Comment | I **love** you guys. Beers on me | I **lovve** you guys. Beers on me |
| Gold label | love | love |
| TF-IDF + logistic regression | love | No label |
| DistilBERT | love | amusement |

Both models missed *love* after one letter was repeated. No baseline score reached 0.65. DistilBERT predicted *amusement* at its 0.15 threshold. An empty prediction differs from an explicit *neutral* label. This is one selected example from 5,427 test comments.

## Run the project

Use Python 3.12 from the repository root. The first baseline run downloads the [official GoEmotions files](https://github.com/google-research/google-research/tree/master/goemotions/data) into `data/`. To work offline, place train.tsv, dev.tsv, test.tsv and emotions.txt there first.

### 1. Set up and reproduce the CPU baseline

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The standalone script writes the 10% comparison for three typo draws and bootstrap estimates to `results/`.

### 2. Evaluate all typo rates and rebuild the demo

```bash
python run_all.py --skip-bert --data-dir data
python build_demo.py
python verify.py
```

The first command writes baseline scores, row predictions and installed versions under `outputs/`, and rebuilds the error-analysis tables (178 errors, categories, manual-review agreement, examples) from the completed review in `error_analysis/`. The builder combines these with the team's [saved predictions](reference/) and [HTML template](demo.template.html). The verifier checks the baseline, primary scores, 27 comparisons and error indices. Keep the test rows in their original order.

### 3. Fine-tune DistilBERT if needed

```bash
python -m pip install -r requirements-full.txt
python smoke.py
python run_all.py --data-dir data --out outputs
python build_demo.py --bert outputs
```

A CUDA GPU is recommended. The smoke test runs a tiny random model without downloading weights. The full run downloads distilbert-base-uncased and trains three models. Omitting `--data-dir data` loads the simplified GoEmotions dataset through Hugging Face. New runs can vary by hardware and software. Keep `reference/` unchanged for comparison.

## How the experiment works

1. Split the data into 43,410 training, 5,426 validation and 5,427 test comments. A comment can have multiple labels among 27 emotions and neutral.
2. Fit word unigram and bigram TF-IDF on clean training data only. Train one balanced logistic regression per label with up to 20,000 features.
3. Fine-tune DistilBERT for two epochs per seed with a maximum length of 128 tokens and learning rate 0.00003. Keep the checkpoint with the lowest validation loss. Choose each model’s global threshold by clean validation macro-F1.
4. Apply deletion, duplication or adjacent swaps to alphabetic words of at least four letters, preserving bracketed placeholders. Test 5%, 10% and 20% selection probabilities with three draws each. Draw 0 at 10% changed 3,719 of 37,661 eligible words in 2,587 comments.
5. Compare predictions on the same rows. Macro-F1 weights all labels equally. Drop in points is 100 × (clean F1 − typo F1). Advantage is the baseline drop minus the DistilBERT drop. Resample paired test rows 1,000 times for percentile intervals.

## Seeds

| What | Seed |
|---|---|
| DistilBERT training (initialization, dropout, data order) | 0, 1, 2 (`TRAIN_SEEDS` in `run_all.py`) |
| Typo generator, comment *i* in draw *g* | *g* × 1,000,003 + *i*; draws 0, 1, 2 at each rate |
| Paired bootstrap (1,000 resamples) and NumPy global seed | 42 (`SEED` in `run_all.py`) |
| Logistic regression (`random_state`) | 42 |
| Manual-review sample of 40 baseline errors | 42 |

## Primary results

10% selection probability, typo draw 0. Confidence intervals refer to the advantage in points. This table is reproduced by `python run_all.py --data-dir data --out outputs` (step 3), which writes `outputs/primary_results.csv`.

| Model | Threshold | Clean F1 | Typo F1 | Drop | Advantage | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF + LR | 0.65 | 0.4473 | 0.4320 | 1.53 | — | — |
| DistilBERT 0 | 0.15 | 0.4249 | 0.4104 | 1.44 | +0.09 | −0.78 to +0.84 |
| DistilBERT 1 | 0.20 | 0.4464 | 0.4311 | 1.53 | +0.001 | −0.95 to +0.87 |
| DistilBERT 2 | 0.20 | 0.4473 | 0.4315 | 1.58 | −0.05 | −0.97 to +0.90 |

[Primary scores](reference/primary_results.csv) · [All comparisons](reference/final_ablation_bootstrap.csv) · [Rate averages](reference/final_ablation_summary.csv) · [Per-emotion scores](reference/per_emotion_3seeds.csv)

Across all three typo draws at 10%, mean drops were 2.06 and 1.57 points respectively. This secondary average includes different corrupted texts from the primary comparison.

## Notebooks and error analysis

- [Main notebook](GoEmotions_Team12.ipynb) includes setup and baseline in ADIM 0–4.5. ADIM 5–9 and legacy report exports concern a preliminary run. For final comparisons use ADIM 5.3–5.5 at the end or the reference tables.
- [Error analysis](error_analysis/Rumeysa_ErrorAnalysis.ipynb) runs through ADIM 4.6.4. In Colab, upload the [completed review](error_analysis/error_analysis_manual_check_40_filled.csv) to the runtime before 4.6.4. The blank sample, examples and detailed rows are in the same folder.
- [Report](reports/Team12_ErrorAnalysis_section.pdf) and [category counts](error_analysis/error_analysis_summary.csv) cover the 178 of 1,626 exact baseline matches that became incorrect. Another 97 changed from incorrect to correct. In 93 of 105 cases that lost a non-neutral emotion, a top-30 keyword was corrupted. This association alone does not establish causation.
- [DistilBERT error analysis](error_analysis/distilbert/) applies the same five categories to the three DistilBERT seeds using the saved predictions, without a GPU. Run `python error_analysis/distilbert/bert_ea.py --data-dir data` after step 2. For seed 1, 154 of 2,053 exact matches became incorrect; only 60 of them are also baseline errors.

## Software versions

| Package | Local verification on Python 3.12.16 | Original notebook output |
|---|---|---|
| scikit-learn | 1.8.0, full baseline rerun | Unrecorded |
| torch | 2.8.0+cpu, smoke test | 2.14.1+cu130 |
| transformers | 4.57.3, smoke test | Unrecorded |

The requirements pin the locally checked versions of these three packages. The original GPU training environment was only partially recorded. Both notebooks now print the three versions and the runner saves `outputs/versions.json`. A null entry means the package was absent during that run.
