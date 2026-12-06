"""Score every listed model on every listed test set.

Reuse a prediction file only if it is at least as new as its joblib.
Refitting therefore cannot leave stale scores in cross_eval.csv.
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd

from rs import SET_NAME
from rs.evaluate import lr, pick_layer_and_C, summary
from rs.paths import CACHE, DATA, MODELS, OUT, ROOT

matplotlib.use("Agg")
print = __import__("functools").partial(print, flush=True)
CSV, DIR, PREDS = OUT / "cross_eval.csv", OUT / "cross_eval", OUT / "cross_eval" / "preds"
FROZEN = {"layer": 13, "C": 0.01}
MODELS_ = [(f"{e}_{k}", e, k) for e in ("acoustic", "xlsr300m")
           for k in ("kannada", "telugu", "hindi", "abc", "d", "abcd")]
TESTS = ["kannada", "telugu", "hindi", "abc", "french"]


def load_pack(enc, kind):
    if kind == "indic":
        meta, root = pd.read_csv(ROOT / "data" / "meta.csv"), CACHE / enc
    else:
        meta, root = pd.read_csv(DATA / "pfc" / "meta.csv"), CACHE / enc / "pfc"
    F = np.load(root / "full.npy").astype(np.float32)
    P = np.load(root / "prefix.npy").astype(np.float32)
    return meta.reset_index(drop=True), F, P


def mask(meta, key, split):
    sp = meta.split.isin([split] if isinstance(split, str) else split)
    langs = {"kannada": ["kannada"], "telugu": ["telugu"], "hindi": ["hindi"],
             "abc": ["kannada", "telugu", "hindi"], "d": ["french"], "french": ["french"], "abcd": None}
    return sp if langs[key] is None else sp & meta.lang.isin(langs[key])


def stack(enc, train_key, splits):
    mi, Fi, _ = load_pack(enc, "indic")
    mf, Ff, _ = load_pack(enc, "french")
    if train_key == "d":
        m, F = mf, Ff
    elif train_key == "abcd":
        m, F = pd.concat([mi, mf], ignore_index=True), np.concatenate([Fi, Ff])
    else:
        m, F = mi, Fi
    tr = np.asarray(mask(m, train_key, splits[0]))
    va = np.asarray(mask(m, train_key, splits[1]))
    return m, F, tr, va


def feats(F, layer):
    return F if F.ndim == 2 else F[:, layer]


def fit(enc, train_key, refit=False):
    MODELS.mkdir(exist_ok=True)
    path = MODELS / f"{enc}_{train_key}.joblib"
    if path.exists() and not refit:
        return joblib.load(path)
    m, F, tr, va = stack(enc, train_key, ["train", "val"])
    y = m.label.values
    if train_key in ("d", "abcd"):
        X, layer, extra = pick_layer_and_C(F, y, tr, va)
        C = extra["C"]
    else:
        layer, C = (None, FROZEN["C"]) if F.ndim == 2 else (FROZEN["layer"], FROZEN["C"])
        X = feats(F, layer)
        extra = {"layer": layer, "C": C}
    fitm = tr | va
    model = lr(C).fit(X[fitm], y[fitm])
    bundle = {"encoder": enc, "train_set": train_key, "layer": layer, "C": C, "model": model, **extra}
    joblib.dump(bundle, path)
    return bundle


def test_pack(enc, test_key):
    kind = "french" if test_key == "french" else "indic"
    meta, F, P = load_pack(enc, kind)
    te = mask(meta, test_key, "test")
    return meta, F, P, te


def score_pair(mid, enc, train_key, test_key, bundle):
    meta, F, _, te = test_pack(enc, test_key)
    te = np.asarray(te)
    X = feats(F, bundle["layer"])
    p = bundle["model"].predict_proba(X[te])[:, 1]
    d = pd.DataFrame({
        "y": meta.label.values[te], "p": p,
        "speaker_id": meta.speaker_id.values[te],
        "wav": meta.wav.values[te],
        "lang": meta.lang.values[te] if "lang" in meta.columns else "french",
    })
    PREDS.mkdir(parents=True, exist_ok=True)
    d.to_csv(PREDS / f"{mid}__{test_key}.csv", index=False)
    s = summary(d)
    seen = {"kannada": {"kannada"}, "telugu": {"telugu"}, "hindi": {"hindi"},
            "abc": {"kannada", "telugu", "hindi", "abc"}, "d": {"french"},
            "abcd": {"kannada", "telugu", "hindi", "abc", "french"}}
    zs = test_key not in seen[train_key]
    return dict(model=mid, encoder=enc, train_set=train_key, test_set=test_key,
                n=s["n"], speakers=int(d.speaker_id.nunique()), auroc=s["auroc"], auroc_ci=s["auroc_ci"],
                acc=s["acc"], acc_ci=s["acc_ci"], zero_shot=bool(zs))


def heatmap(df, enc):
    import matplotlib.pyplot as plt
    rows = ["kannada", "telugu", "hindi", "abc"]
    cols = rows
    M = np.array([[df[(df.encoder == enc) & (df.train_set == r) & (df.test_set == c)].auroc.mean() for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(M, cmap="viridis", vmin=0.5, vmax=1.0)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.8 else "k")
    ticks = [SET_NAME[r] for r in rows]
    ax.set_xticks(range(4), ticks)
    ax.set_yticks(range(4), [f"train {t}" for t in ticks])
    title = "XLS-R" if enc == "xlsr300m" else "Acoustic"
    ax.set_title(f"{title} Indic AUROC")
    plt.colorbar(im)
    fig.tight_layout()
    fig.savefig(DIR / f"heatmap_auroc_{enc}.png", dpi=130)
    plt.close()


def _fresh(pred_path, job_path):
    return pred_path.exists() and job_path.exists() and pred_path.stat().st_mtime >= job_path.stat().st_mtime


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true", help="refit every head even if a joblib exists")
    a = ap.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    rows = []
    for mid, enc, tr in MODELS_:
        bundle = fit(enc, tr, refit=a.refit)
        job_path = MODELS / f"{enc}_{tr}.joblib"
        for te in TESTS:
            pred_path = PREDS / f"{mid}__{te}.csv"
            if _fresh(pred_path, job_path) and len(old):
                hit = old[(old.model == mid) & (old.test_set == te)]
                if len(hit):
                    rows.append(hit.iloc[0].to_dict())
                    continue
            rec = score_pair(mid, enc, tr, te, bundle)
            rows.append(rec)
            print(rec)
            if rec["test_set"] == "french" and rec["auroc"] >= 0.995:
                pd.DataFrame(rows).to_csv(CSV, index=False)
                raise SystemExit(f"suspicious near-perfect French AUROC: {rec}")
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    for enc in ("acoustic", "xlsr300m"):
        heatmap(df, enc)
    lines = ["# KTHF vs KTH AUROC on Indic", ""]
    for enc in ("acoustic", "xlsr300m"):
        lines.append(f"## {enc}")
        for L in ("kannada", "telugu", "hindi"):
            auroc_kth = df[(df.encoder == enc) & (df.train_set == "abc") & (df.test_set == L)].auroc.mean()
            auroc_kthf = df[(df.encoder == enc) & (df.train_set == "abcd") & (df.test_set == L)].auroc.mean()
            lines.append(f"- {L}: KTH {auroc_kth:.3f} -> KTHF {auroc_kthf:.3f}  ({auroc_kthf - auroc_kth:+.3f})")
    (DIR / "kthf_vs_kth.md").write_text("\n".join(lines) + "\n")
    old = DIR / "abcd_vs_abc.md"
    if old.exists():
        old.unlink()


if __name__ == "__main__":
    main()
