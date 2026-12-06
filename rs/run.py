"""Reproduce pipeline: check inputs, embed, train, score, time.

Usage:
  python run_all.py
  python run_all.py --skip-embed --skip-eval --skip-timing
  python -m rs.embed --encoder xlsr300m --meta data/pfc/meta.csv --clips data/pfc/clips --subdir pfc
"""
import argparse
import functools
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from rs.embed import PREFIXES, cache_status, run as embed_run
from rs.encoders import assert_clip_format
from rs.paths import CACHE, DATA, MODELS, OUT, ROOT

print = functools.partial(print, flush=True)
INDIC_META = ROOT / "data" / "meta.csv"
INDIC_CLIPS = ROOT / "data" / "clips"
PFC_META = DATA / "pfc" / "meta.csv"
PFC_CLIPS = DATA / "pfc" / "clips"
EX_INDIC = ("ka00011", "te02052", "hi02647")
EX_FR = "fr00004"


def check_splits(meta, name):
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ov = set(meta[meta.split == a].speaker_id) & set(meta[meta.split == b].speaker_id)
        if ov:
            raise SystemExit(f"{name} speaker leak {a}/{b}: {sorted(ov)[:5]}")
        print(f"{name} {a}/{b} speaker overlap: 0")


def prepare_inputs():
    if not INDIC_META.exists():
        raise SystemExit(f"missing {INDIC_META}")
    mi = pd.read_csv(INDIC_META)
    need = set(mi.wav)
    have = {p.name for p in INDIC_CLIPS.glob("*.wav")} if INDIC_CLIPS.exists() else set()
    if need - have:
        raise SystemExit(f"{len(need - have)} Indic clips missing; run: python get_data.py")
    print(f"Indic clips ready: {len(need)}")
    if not PFC_META.exists() or not PFC_CLIPS.exists():
        raise SystemExit("French clips missing; run: python -m rs.prepare_pfc")
    mf = pd.read_csv(PFC_META)
    fneed = set(mf.wav)
    fhave = {p.name for p in PFC_CLIPS.glob("*.wav")}
    if fneed - fhave:
        raise SystemExit(f"{len(fneed - fhave)} French clips missing; run: python -m rs.prepare_pfc")
    print(f"French clips ready: {len(fneed)}")
    check_splits(mi, "Indic")
    check_splits(mf, "French")
    paths = [INDIC_CLIPS / w for w in mi.wav] + [PFC_CLIPS / w for w in mf.wav]
    assert_clip_format(paths)
    return mi, mf


def embed_corpus(name, meta_path, clips_path, subdir, skip, batch):
    meta = pd.read_csv(meta_path)
    st = cache_status(name, meta, Path(clips_path), subdir)
    if st in ("ok", "stamp"):
        print(f"[{name}/{subdir or 'indic'}] fingerprint {st}")
        if skip:
            return
        embed_run(name, batch=batch, subdir=subdir, meta=meta_path, clips=clips_path)
        return
    if skip:
        raise SystemExit(
            f"cache fingerprint miss for {name}/{subdir or 'indic'}; rerun without --skip-embed"
        )
    embed_run(name, batch=batch, subdir=subdir, meta=meta_path, clips=clips_path)


def export_heads():
    rows = []
    for p in sorted(MODELS.glob("*.joblib")):
        b = joblib.load(p)
        rec = {
            "encoder": b.get("encoder"),
            "train_set": b.get("train_set"),
            "layer": b.get("layer"),
            "C": b.get("C"),
            "file": p.name,
        }
        by_l = b.get("val_auroc_by_layer")
        if by_l:
            rec["val_auroc_by_layer"] = {str(k): v for k, v in by_l.items()}
            rec["val_auroc"] = max(by_l.values())
        rows.append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "heads.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'heads.json'} ({len(rows)} heads)")


def _trace(meta, F, P, bundle, clip_id):
    test = meta[meta.split == "test"].reset_index(drop=True)
    hit = test[test.clip_id == clip_id]
    if not len(hit):
        raise SystemExit(f"example {clip_id} is not in the test split")
    i = int(hit.index[0])
    from rs.timing import probs_of
    te = (meta.split == "test").values
    p = probs_of(bundle["model"], F, P, te, bundle["layer"])[i]
    r = hit.iloc[0]
    return {
        "wav": r.wav, "clip_id": r.clip_id, "split": r.split, "label": int(r.label),
        "speaker_id": r.speaker_id, "duration": float(r.duration),
        "prefixes": PREFIXES, "p": [float(x) for x in p],
    }


def export_examples():
    from rs.timing import pack
    mi, Fi, Pi, _ = pack("xlsr300m", "indic")
    kth = joblib.load(MODELS / "xlsr300m_abc.joblib")
    out = {"indic": [_trace(mi, Fi, Pi, kth, cid) for cid in EX_INDIC]}
    if PFC_META.exists() and (CACHE / "xlsr300m" / "pfc" / "full.npy").exists():
        mf, Ff, Pf, _ = pack("xlsr300m", "french")
        fr = joblib.load(MODELS / "xlsr300m_d.joblib")
        out["french"] = _trace(mf, Ff, Pf, fr, EX_FR)
        out["french_zero_shot_abc"] = _trace(mf, Ff, Pf, kth, EX_FR)
    (OUT / "examples_scores.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'examples_scores.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Embed, train, score, and time the classifier.")
    ap.add_argument("--skip-embed", action="store_true", help="reuse caches if fingerprints match")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--refit", action="store_true", help="refit every head")
    ap.add_argument("--batch", type=int, default=None)
    a = ap.parse_args(argv)

    t0 = time.time()

    def step(msg):
        print(f"\n=== [{time.time() - t0:6.0f}s] {msg}")

    step("check clips, formats, splits")
    prepare_inputs()

    step("embed Indic + French")
    for enc in ("acoustic", "xlsr300m"):
        embed_corpus(enc, INDIC_META, INDIC_CLIPS, "", a.skip_embed, a.batch)
        embed_corpus(enc, PFC_META, PFC_CLIPS, "pfc", a.skip_embed, a.batch)

    if not a.skip_eval:
        from rs import cross_eval
        step("cross_eval")
        cross_eval.main(["--refit"] if a.refit else [])
    else:
        print("skip eval")

    step("report artifacts")
    export_heads()
    export_examples()

    if not a.skip_timing:
        from rs import timing
        step("timing")
        timing.main()
    else:
        print("skip timing")
    step("done — open notebooks/rs_classifier.ipynb")


cli = main

if __name__ == "__main__":
    main()
