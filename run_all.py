"""
Team 12 – GoEmotions: Do typos fool emotion classifiers?

Run the main model comparisons:

    python run_all.py                      # full run (needs a GPU, ~25-30 min on a T4)
    python run_all.py --skip-bert          # baseline only (CPU, ~1 min)
    python run_all.py --data-dir data/     # use local GoEmotions TSV files instead of Hugging Face

Outputs (in --out, default ./outputs):
    baseline_results.json          baseline dev/test scores, threshold
    baseline_typo_draws.csv        baseline drop for 3 rates x 3 typo draws
    primary_results.csv            per training seed: clean/typo macro-F1, advantage, 95% CI (10%, draw 0)
    final_ablation_bootstrap.csv   27 comparisons (3 seeds x 3 rates x 3 draws) with 95% CIs
    final_ablation_summary.csv     mean advantage per typo rate
    per_emotion_3seeds.csv         per-emotion drops and advantage with 95% CIs (10%)
    preds_seed{0,1,2}.npz          DistilBERT test predictions
"""

import argparse
import json
import math
import platform
import random
import re
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42  # global seed: NumPy, bootstrap
RATES = [0.05, 0.10, 0.20]  # typo probability per eligible word
DRAWS = [0, 1, 2]  # typo draws; draw 0 at 10% is the pre-registered primary test
TRAIN_SEEDS = [0, 1, 2]  # DistilBERT training seeds
B = 1000  # bootstrap resamples
BASE_GRID = np.round(np.arange(0.10, 0.851, 0.05), 2)
BERT_GRID = np.round(np.arange(0.10, 0.901, 0.05), 2)

MODEL_ID = "distilbert-base-uncased"
(
    MAX_LENGTH,
    TRAIN_EPOCHS,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    GRAD_ACCUM,
    LEARNING_RATE,
) = 128, 2, 16, 64, 2, 3e-5


# ---------------------------------------------------------------- data
def load_data(data_dir):
    if data_dir:  # GitHub TSV files: text \t comma-separated label ids \t comment id
        d = Path(data_dir)
        names = [
            line.strip()
            for line in (d / "emotions.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        def read(split):
            df = pd.read_csv(
                d / f"{split}.tsv",
                sep="\t",
                header=None,
                names=["text", "labels", "id"],
                keep_default_na=False,
                dtype=str,
            )
            return df.text.tolist(), [[int(x) for x in s.split(",")] for s in df.labels]

        (Xtr, Ltr), (Xva, Lva), (Xte, Lte) = read("train"), read("dev"), read("test")
    else:
        from datasets import load_dataset

        ds = load_dataset("google-research-datasets/go_emotions", "simplified")
        names = ds["train"].features["labels"].feature.names
        Xtr, Ltr = ds["train"]["text"], ds["train"]["labels"]
        Xva, Lva = ds["validation"]["text"], ds["validation"]["labels"]
        Xte, Lte = ds["test"]["text"], ds["test"]["labels"]
    mlb = MultiLabelBinarizer(classes=list(range(len(names))))
    return (
        list(Xtr),
        mlb.fit_transform(Ltr),
        list(Xva),
        mlb.transform(Lva),
        list(Xte),
        mlb.transform(Lte),
        list(names),
    )


def yazim_hatasi_ekle(metin, oran=0.10, seed=42):
    """Synthetic typo generator (identical to the notebook, ADIM 3)."""
    rng = random.Random(seed)
    parcalar = re.findall(r"\[[^\[\]\n]*\]|[A-Za-z]+|[^A-Za-z\[\]]+|[\[\]]", metin)
    degisen = uygun = 0
    for j, kelime in enumerate(parcalar):
        if kelime.startswith("[") and kelime.endswith("]"):
            continue
        if not re.fullmatch(r"[A-Za-z]{4,}", kelime):
            continue
        uygun += 1
        if rng.random() >= oran:
            continue
        i = rng.randint(1, len(kelime) - 2)
        tur = rng.choice(["sil", "tekrar", "yer_degistir"])
        if tur == "sil":
            yeni = kelime[:i] + kelime[i + 1 :]
        elif tur == "tekrar":
            yeni = kelime[:i] + kelime[i] + kelime[i:]
        else:
            yeni = kelime[:i] + kelime[i + 1] + kelime[i] + kelime[i + 2 :]
        if yeni != kelime:
            parcalar[j] = yeni
            degisen += 1
    return "".join(parcalar), degisen, uygun


def macro(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))


# ---------------------------------------------------------------- paired bootstrap
class Bootstrap:
    """Row 0 = observed value; rows 1..B = resamples (same resamples for every prediction set)."""

    def __init__(self, y, n_boot=B, seed=SEED):
        self.y = np.asarray(y).astype(np.int8)
        n = len(self.y)
        rng = np.random.default_rng(seed)
        W = np.stack(
            [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]
        ).astype(np.float32)
        self.W = np.vstack([np.ones((1, n), np.float32), W])

    def per_label_f1(self, p):
        y = self.y
        tp = (y & p).astype(np.float32)
        fp = ((1 - y) & p).astype(np.float32)
        fn = (y & (1 - p)).astype(np.float32)
        TP, FP, FN = self.W @ tp, self.W @ fp, self.W @ fn
        d = 2 * TP + FP + FN
        return np.where(d > 0, 2 * TP / np.where(d > 0, d, 1), 0)

    def macro_f1(self, p):
        return self.per_label_f1(p).mean(1)


# ---------------------------------------------------------------- error analysis (Rümeysa, ADIM 4.6)
CAT_EN = {"1. Boş tahmin": "1. Empty prediction", "2. Neutral'a kayma": "2. Shift to neutral",
          "3. Fazladan etiket ekleme": "3. Spurious extra label",
          "4. Çok etiketli kısmi kayıp": "4. Partial loss (multi-label)",
          "5. Yanlış etikete kayma": "5. Shift to a wrong emotion"}


def error_analysis(clf, tfidf, Xte, Xte_typo, yte, p_clean, p_typo, names, out, manual_csv):
    """Baseline errors caused by typos (10%, draw 0): exactly right on clean text, wrong with typos."""
    tok = r"\[[^\[\]\n]*\]|[A-Za-z]+|[^A-Za-z\[\]]+|[\[\]]"
    labs = lambda row: [names[j] for j in range(len(row)) if row[j] == 1]
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if isinstance(s, str) else []
    right_clean = (p_clean == yte).all(axis=1)
    idx = np.where(right_clean & (p_typo != yte).any(axis=1))[0]

    feats = tfidf.get_feature_names_out(); vocab = tfidf.vocabulary_
    single = np.array([" " not in f for f in feats])
    keywords = {}
    for j, n in enumerate(names):  # top-30 single-word features per emotion
        coef = np.where(single, clf.estimators_[j].coef_[0], -np.inf)
        keywords[n] = set(feats[np.argsort(coef)[::-1][:30]])

    rows = []
    for i in idx:
        gold, pt = labs(yte[i]), labs(p_typo[i])
        a, b = re.findall(tok, Xte[i]), re.findall(tok, Xte_typo[i])
        changed = [(x, y) for x, y in zip(a, b) if x != y]
        lost = [e for e in gold if e not in pt]; gained = [e for e in pt if e not in gold]
        if not pt: cat = "1. Empty prediction"
        elif set(pt) == {"neutral"} and set(gold) - {"neutral"}: cat = "2. Shift to neutral"
        elif not lost: cat = "3. Spurious extra label"
        elif not gained and len(gold) >= 2: cat = "4. Partial loss (multi-label)"
        else: cat = "5. Shift to a wrong emotion"
        kw = any(x.lower() in keywords[e] for e in lost for x, _ in changed)
        emo_lost = any(e != "neutral" for e in lost)
        rows.append({"idx": int(i), "text_clean": Xte[i], "text_typo": Xte_typo[i],
                     "changed_words": ", ".join(f"{x}\u2192{y}" for x, y in changed),
                     "gold": ", ".join(gold), "pred_clean": ", ".join(labs(p_clean[i])),
                     "pred_typo": ", ".join(pt) if pt else "(empty)", "lost": ", ".join(lost),
                     "gained": ", ".join(gained), "keyword_typo": kw,
                     "typo_is_real_word": any(y.lower() in vocab for _, y in changed),
                     "category": cat, "emotion_lost": emo_lost, "keyword_typo_emotion": emo_lost and kw})
    err = pd.DataFrame(rows)
    err.to_csv(out / "error_analysis_all_errors.csv", index=False)
    tab = err.groupby("category").agg(n=("idx", "size"), emotion_lost=("emotion_lost", "sum"),
                                      keyword_typo=("keyword_typo_emotion", "sum")).reset_index()
    tab["share_%"] = (100 * tab.n / tab.n.sum()).round(1)
    tab = pd.concat([tab, pd.DataFrame([{"category": "Total", "n": tab.n.sum(), "emotion_lost": tab.emotion_lost.sum(),
                                         "keyword_typo": tab.keyword_typo.sum(), "share_%": 100.0}])], ignore_index=True)
    tab.to_csv(out / "error_analysis_summary.csv", index=False)
    back = int(((p_typo == yte).all(axis=1) & ~right_clean).sum())
    print(f"\nError analysis: {len(err)} of {int(right_clean.sum())} exactly-right comments became wrong "
          f"({back} the other way); {int(err.typo_is_real_word.sum())} typos formed a known word")
    print(tab.to_string(index=False))

    if not Path(manual_csv).exists():  # manual review of 40 sampled errors (seed 42), filled in by hand
        print(f"(manual review file {manual_csv} not found: agreement and examples skipped)")
        return
    m = pd.read_csv(manual_csv, keep_default_na=False)
    applicable = m[m.anahtar_dogru_mu != "-"]
    print(f"Manual check: category rule {(m.kategori_dogru_mu == 'E').sum()}/{len(m)}, keyword rule "
          f"{(applicable.anahtar_dogru_mu == 'E').sum()}/{len(applicable)}, debatable gold labels "
          f"{m['not'].str.contains('Gold debatable').sum()}")
    m["category"] = m.kategori.map(CAT_EN)
    good = m[(m.kategori_dogru_mu == "E") & m.anahtar_dogru_mu.isin(["E", "-"]) & (m["not"] == "")
             & ~m.text_clean.str.contains("fuck|cunt", case=False)]
    ex = (good.assign(L=good.text_clean.str.len()).sort_values("L").groupby("category").head(1)
          .sort_values("category")[["category", "idx", "text_clean", "text_typo", "changed_words", "gold", "pred_typo"]]
          .rename(columns={"pred_typo": "pred_typo_baseline"}))
    ex["pred_typo_baseline"] = ex.pred_typo_baseline.replace("(boş)", "(empty)")
    ex.to_csv(out / "error_analysis_examples.csv", index=False)


# ---------------------------------------------------------------- DistilBERT
def run_bert(Xtr, ytr, Xva, yva, test_sets, n_labels, out):
    import torch
    import transformers
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no GPU found; DistilBERT training will be very slow.")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    class EmotionDataset(Dataset):
        def __init__(self, texts, labels=None):
            self.enc = tok(
                list(texts),
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
            )
            self.labels = labels

        def __len__(self):
            return len(self.enc["input_ids"])

        def __getitem__(self, i):
            d = {
                "input_ids": torch.tensor(self.enc["input_ids"][i], dtype=torch.long),
                "attention_mask": torch.tensor(
                    self.enc["attention_mask"][i], dtype=torch.long
                ),
            }
            if self.labels is not None:
                d["labels"] = torch.tensor(self.labels[i], dtype=torch.float32)
            return d

    @torch.no_grad()
    def predict(m, loader):
        m.eval()
        out_ = []
        for b in tqdm(loader, desc="predict", leave=False):
            b = {k: v.to(device) for k, v in b.items()}
            out_.append(
                torch.sigmoid(
                    m(
                        input_ids=b["input_ids"], attention_mask=b["attention_mask"]
                    ).logits
                )
                .float()
                .cpu()
                .numpy()
            )
        return np.vstack(out_)

    @torch.no_grad()
    def val_loss(m, loader):
        m.eval()
        tot = 0.0
        cnt = 0
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            tot += float(m(**b).loss.item()) * len(b["input_ids"])
            cnt += len(b["input_ids"])
        return tot / cnt

    train_ds = EmotionDataset(Xtr, ytr)
    val_loader = DataLoader(EmotionDataset(Xva, yva), batch_size=EVAL_BATCH_SIZE)
    test_loaders = {
        k: DataLoader(EmotionDataset(v), batch_size=EVAL_BATCH_SIZE)
        for k, v in test_sets.items()
    }
    use_amp = device.type == "cuda"

    preds = {}
    for s in TRAIN_SEEDS:
        transformers.set_seed(s)
        loader = DataLoader(
            train_ds,
            batch_size=TRAIN_BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(s),
        )
        m = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, num_labels=n_labels, problem_type="multi_label_classification"
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        total = math.ceil(len(loader) / GRAD_ACCUM) * TRAIN_EPOCHS
        sch = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * total)), total)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, best_state = float("inf"), None
        for ep in range(TRAIN_EPOCHS):
            m.train()
            opt.zero_grad(set_to_none=True)
            for step, b in enumerate(tqdm(loader, desc=f"seed {s} epoch {ep + 1}")):
                b = {k: v.to(device) for k, v in b.items()}
                with torch.autocast(device.type, enabled=use_amp):
                    loss = m(**b).loss
                scaler.scale(loss / GRAD_ACCUM).backward()
                if (step + 1) % GRAD_ACCUM == 0 or step + 1 == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sch.step()
                    opt.zero_grad(set_to_none=True)
            vl = val_loss(m, val_loader)
            print(f"seed {s} epoch {ep + 1}: val loss {vl:.4f}")
            if vl < best:
                best, best_state = (
                    vl,
                    {k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
                )
        m.load_state_dict(best_state)
        pv = predict(m, val_loader)
        scores = [macro(yva, (pv >= t).astype(int)) for t in BERT_GRID]
        th = float(BERT_GRID[int(np.argmax(scores))])
        print(f"seed {s}: dev threshold {th}, dev macro-F1 {max(scores):.4f}")
        preds[s] = {
            "threshold": th,
            "dev_macro_f1": max(scores),
            **{
                k: (predict(m, loader) >= th).astype(np.int8)
                for k, loader in test_loaders.items()
            },
        }
        np.savez_compressed(
            out / f"preds_seed{s}.npz",
            **{str(k): v for k, v in preds[s].items() if isinstance(v, np.ndarray)},
        )
        del m
        torch.cuda.empty_cache()
    return preds


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument(
        "--data-dir",
        default=None,
        help="folder with train/dev/test.tsv and emotions.txt",
    )
    ap.add_argument(
        "--skip-bert", action="store_true", help="baseline and error analysis only (no GPU needed)"
    )
    ap.add_argument(
        "--manual-csv",
        default="error_analysis/error_analysis_manual_check_40_filled.csv",
        help="hand-filled review of 40 sampled baseline errors",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version()}
    for package in [
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "transformers",
        "datasets",
        "tqdm",
    ]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    (out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    print(versions)
    random.seed(SEED)
    np.random.seed(SEED)

    Xtr, ytr, Xva, yva, Xte, yte, names = load_data(args.data_dir)
    print(f"train {len(Xtr)} | dev {len(Xva)} | test {len(Xte)} | labels {len(names)}")

    # typo test sets: comment i in draw g uses seed g*1_000_003 + i
    typo_texts = {
        (r, g): [
            yazim_hatasi_ekle(t, oran=r, seed=g * 1_000_003 + i)[0]
            for i, t in enumerate(Xte)
        ]
        for r in RATES
        for g in DRAWS
    }
    stats = [yazim_hatasi_ekle(t, oran=0.10, seed=i) for i, t in enumerate(Xte)]
    print(
        f"10%, draw 0: {sum(s[1] for s in stats)} of {sum(s[2] for s in stats)} eligible words changed, "
        f"in {sum(s[1] > 0 for s in stats)} comments"
    )

    # baseline
    t0 = time.time()
    tfidf = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    clf = OneVsRestClassifier(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        n_jobs=1,
    )
    clf.fit(tfidf.fit_transform(Xtr), ytr)
    print(f"baseline trained in {time.time() - t0:.1f} s")
    pv = clf.predict_proba(tfidf.transform(Xva))
    dev_scores = [macro(yva, (pv >= t).astype(int)) for t in BASE_GRID]
    th_b = float(BASE_GRID[int(np.argmax(dev_scores))])

    def bpred(texts):
        return (clf.predict_proba(tfidf.transform(texts)) >= th_b).astype(np.int8)

    bp_clean = bpred(Xte)
    bp = {k: bpred(v) for k, v in typo_texts.items()}
    np.savez_compressed(
        out / "baseline_demo.npz",
        clean=bp_clean,
        typo=bp[(0.10, 0)],
        gold=yte,
        labels=names,
    )
    base_clean = macro(yte, bp_clean)
    neutral = np.zeros_like(yte)
    neutral[:, names.index("neutral")] = 1
    (out / "baseline_results.json").write_text(
        json.dumps(
            {
                "threshold": th_b,
                "dev_macro_f1": max(dev_scores),
                "clean_macro_f1": base_clean,
                "typo10_draw0_macro_f1": macro(yte, bp[(0.10, 0)]),
                "always_neutral_macro_f1": macro(yte, neutral),
            },
            indent=2,
        )
    )
    bt = pd.DataFrame(
        [
            {
                "rate": r,
                "draw": g,
                "typo_macro_f1": macro(yte, bp[(r, g)]),
                "drop_pts": 100 * (base_clean - macro(yte, bp[(r, g)])),
            }
            for r in RATES
            for g in DRAWS
        ]
    )
    bt.to_csv(out / "baseline_typo_draws.csv", index=False)
    print(
        f"baseline: threshold {th_b}, dev {max(dev_scores):.4f}, clean {base_clean:.4f}, "
        f"typo (10%, draw 0) {macro(yte, bp[(0.10, 0)]):.4f}"
    )
    print(bt.round(4).to_string(index=False))
    error_analysis(clf, tfidf, Xte, typo_texts[(0.10, 0)], yte, bp_clean, bp[(0.10, 0)],
                   names, out, args.manual_csv)
    if args.skip_bert:
        print(f"\nDone (baseline only). Outputs in {out.resolve()}")
        return

    # DistilBERT, 3 training seeds
    test_sets = {"clean": Xte, **typo_texts}
    tp = run_bert(Xtr, ytr, Xva, yva, test_sets, len(names), out)

    # paired bootstrap
    bs = Bootstrap(yte)
    fb_clean = bs.macro_f1(bp_clean)
    rows, prim = [], []
    for s in TRAIN_SEEDS:
        ft_clean = bs.macro_f1(tp[s]["clean"])
        for r in RATES:
            for g in DRAWS:
                fb_t, ft_t = bs.macro_f1(bp[(r, g)]), bs.macro_f1(tp[s][(r, g)])
                adv = (fb_clean - fb_t) - (ft_clean - ft_t)
                lo, hi = np.percentile(adv[1:], [2.5, 97.5])
                rows.append(
                    {
                        "train_seed": s,
                        "rate": r,
                        "draw": g,
                        "base_drop": 100 * (fb_clean[0] - fb_t[0]),
                        "trans_drop": 100 * (ft_clean[0] - ft_t[0]),
                        "advantage": 100 * adv[0],
                        "ci_low": 100 * lo,
                        "ci_high": 100 * hi,
                        "ci_above_0": lo > 0,
                    }
                )
                if r == 0.10 and g == 0:
                    prim.append(
                        {
                            "train_seed": s,
                            "dev_threshold": tp[s]["threshold"],
                            "dev_macro_f1": tp[s]["dev_macro_f1"],
                            "clean_macro_f1": ft_clean[0],
                            "typo_macro_f1": ft_t[0],
                            "drop_pts": 100 * (ft_clean[0] - ft_t[0]),
                            "advantage_pts": 100 * adv[0],
                            "ci_low": 100 * lo,
                            "ci_high": 100 * hi,
                        }
                    )
    res = pd.DataFrame(rows)
    res.to_csv(out / "final_ablation_bootstrap.csv", index=False)
    pd.DataFrame(prim).to_csv(out / "primary_results.csv", index=False)
    summary = res.groupby("rate").agg(
        base_drop=("base_drop", "mean"),
        trans_drop=("trans_drop", "mean"),
        adv_mean=("advantage", "mean"),
        adv_std=("advantage", "std"),
        n_ci_above_0=("ci_above_0", "sum"),
    )
    summary.to_csv(out / "final_ablation_summary.csv")
    print("\nPrimary test (10%, draw 0):")
    print(pd.DataFrame(prim).round(4).to_string(index=False))
    print("\nAblation summary:")
    print(summary.round(2))

    # per emotion, 10% typos, averaged over seeds and draws
    R = 0.10
    fb_c = bs.per_label_f1(bp_clean)
    base_drop_l = np.mean([fb_c - bs.per_label_f1(bp[(R, g)]) for g in DRAWS], axis=0)
    trans_clean_l = np.mean(
        [bs.per_label_f1(tp[s]["clean"]) for s in TRAIN_SEEDS], axis=0
    )
    trans_drop_l = np.mean(
        [
            bs.per_label_f1(tp[s]["clean"]) - bs.per_label_f1(tp[s][(R, g)])
            for s in TRAIN_SEEDS
            for g in DRAWS
        ],
        axis=0,
    )
    adv_l = base_drop_l - trans_drop_l
    lo, hi = np.percentile(adv_l[1:], [2.5, 97.5], axis=0)
    emo = pd.DataFrame(
        {
            "emotion": names,
            "support": bs.y.sum(0),
            "base_clean_f1": 100 * fb_c[0],
            "trans_clean_f1": 100 * trans_clean_l[0],
            "base_drop": 100 * base_drop_l[0],
            "trans_drop": 100 * trans_drop_l[0],
            "advantage": 100 * adv_l[0],
            "ci_low": 100 * lo,
            "ci_high": 100 * hi,
        }
    )
    emo["ci_excludes_0"] = (emo.ci_low > 0) | (emo.ci_high < 0)
    emo.sort_values("base_drop", ascending=False).to_csv(
        out / "per_emotion_3seeds.csv", index=False
    )
    print(f"\nDone. Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
