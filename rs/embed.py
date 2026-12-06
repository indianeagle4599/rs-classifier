"""Cache features for one encoder: full clips (all splits) + causal prefixes (test clips).

Usage: python -m rs.embed --encoder xlsr300m [--batch 16]
       python -m rs.embed --encoder xlsr300m --meta data/pfc/meta.csv --clips data/pfc/clips --subdir pfc
GPU is used automatically when CUDA is available. Caches are reused only if the fingerprint matches.
"""
import argparse
import functools
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rs.encoders import SR, XLSR_REV, device, get_encoder, load_raw, preprocess
from rs.paths import CACHE, ROOT

print = functools.partial(print, flush=True)
PREFIXES = [0.5, 1, 2, 3, 5, 8]
PREPROCESS = {"trim_top_db": 35, "target_rms": 0.05, "min_keep_s": 0.25}


def encoder_spec(name):
    if name == "xlsr300m":
        return {"name": name, "model_id": "facebook/wav2vec2-xls-r-300m",
                "revision": XLSR_REV, "precision": "fp16_if_cuda"}
    return {"name": name, "kind": "acoustic_cues_mfcc", "precision": "float32"}


def wav_sig(path):
    p = Path(path)
    if not p.exists():
        return {"size": None, "sha": None}
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(8192))
        if size > 16384:
            f.seek(size - 8192)
            h.update(f.read(8192))
    h.update(str(size).encode())
    return {"size": size, "sha": h.hexdigest()[:16]}


def manifest_for(name, meta, clips_path):
    rows = []
    for r in meta.itertuples():
        sig = wav_sig(clips_path / r.wav)
        rows.append({
            "clip_id": getattr(r, "clip_id", Path(r.wav).stem),
            "split": r.split, "wav": r.wav,
            "size": sig["size"], "sha": sig["sha"],
        })
    return {
        "encoder": encoder_spec(name),
        "prefixes": PREFIXES, "sr": SR, "preprocess": PREPROCESS,
        "n": len(meta), "n_test": int((meta.split == "test").sum()),
        "clips": rows,
    }


def manifest_ok(got, expected):
    keys = ("encoder", "prefixes", "sr", "preprocess", "n", "n_test")
    if any(got.get(k) != expected.get(k) for k in keys):
        return False
    a, b = got.get("clips") or [], expected.get("clips") or []
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if [x.get(k) for k in ("clip_id", "split", "wav", "size", "sha")] != \
           [y.get(k) for k in ("clip_id", "split", "wav", "size", "sha")]:
            return False
    return True


def npy_rows(path):
    return int(np.load(path, mmap_mode="r").shape[0])


def cache_dir(name, subdir=""):
    return CACHE / name / subdir if subdir else CACHE / name


def write_manifest(out, expected):
    (out / "manifest.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")


def cache_status(name, meta, clips_path, subdir=""):
    """Return 'ok', 'stamp' (npy present, write fingerprint), or 'miss'."""
    out = cache_dir(name, subdir)
    full, pref, man = out / "full.npy", out / "prefix.npy", out / "manifest.json"
    n_test = int((meta.split == "test").sum())
    if not full.exists() or not pref.exists():
        return "miss"
    if npy_rows(full) != len(meta) or npy_rows(pref) != n_test:
        return "miss"
    expected = manifest_for(name, meta, clips_path)
    if man.exists() and manifest_ok(json.loads(man.read_text(encoding="utf-8")), expected):
        return "ok"
    if man.exists():
        return "miss"
    write_manifest(out, expected)
    return "stamp"


def _empty_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _feats(enc, clips, batch):
    if enc.uses_gpu:
        out, i = [], 0
        while i < len(clips):
            b = min(batch, len(clips) - i)
            try:
                out.extend(enc.embed_batch(clips[i:i + b]))
                i += b
            except (RuntimeError, Exception) as e:
                msg = str(e).lower()
                if ("out of memory" not in msg and "cuda" not in msg) or b == 1:
                    raise
                print(f"[{enc.name}] CUDA OOM at batch={b}, retrying with batch=1")
                _empty_cuda()
                batch = 1
        return out
    return [enc.embed(c) for c in clips]


def run(name, no_stream=False, batch=None, subdir="", meta=None, clips=None):
    meta_path = Path(meta or os.environ.get("RS_META", ROOT / "data" / "meta.csv"))
    clips_path = Path(clips or os.environ.get("RS_WAV", ROOT / "data" / "clips"))
    meta = pd.read_csv(meta_path)
    out = cache_dir(name, subdir)
    out.mkdir(parents=True, exist_ok=True)
    st = cache_status(name, meta, clips_path, subdir)
    if st in ("ok", "stamp") and (no_stream or (out / "prefix.npy").exists()):
        print(f"[{name}] cache {st} in {out} (n={len(meta)})")
        return
    for npy in ("full.npy", "prefix.npy"):
        p = out / npy
        if p.exists():
            print(f"[{name}] cache fingerprint mismatch, dropping {p.name}")
            p.unlink()
    enc = get_encoder(name)
    dev = device() if enc.uses_gpu else "cpu"
    if batch is None:
        batch = 8 if dev == "cuda" else 1
    print(f"[{name}] device={dev} batch={batch} clips={len(meta)} meta={meta_path}")
    expected = manifest_for(name, meta, clips_path)
    if not (out / "full.npy").exists():
        order = np.argsort(meta.duration.values)
        feats, t0, chunk = [None] * len(meta), time.time(), max(batch, 64)
        for s in range(0, len(order), chunk):
            idx = order[s:s + chunk]
            ys = [preprocess(load_raw(clips_path / meta.wav.iloc[i])) for i in idx]
            for i, f in zip(idx, _feats(enc, ys, batch)):
                feats[i] = np.asarray(f, dtype=np.float16)
            print(f"[{name}] full {min(s + chunk, len(order))}/{len(order)}  {time.time() - t0:.0f}s")
        np.save(out / "full.npy", np.stack(feats))
        _empty_cuda()
    if not no_stream and not (out / "prefix.npy").exists():
        test = meta[meta.split == "test"]
        feats, t0 = [], time.time()
        pbatch = min(batch, len(PREFIXES))
        for i, w in enumerate(test.wav):
            y = load_raw(clips_path / w)
            pre = [preprocess(y[: int(p * SR)]) for p in PREFIXES]
            feats.append(np.stack([np.asarray(f, dtype=np.float16) for f in _feats(enc, pre, pbatch)]))
            if i % 100 == 0:
                print(f"[{name}] prefixes {i}/{len(test)}  {time.time() - t0:.0f}s")
        np.save(out / "prefix.npy", np.stack(feats))
    write_manifest(out, expected)
    print(f"[{name}] cache ready in {out}")


def cli(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--subdir", default="", help="e.g. pfc → data/cache/<encoder>/pfc/")
    ap.add_argument("--meta", type=Path, help="meta CSV (default data/meta.csv)")
    ap.add_argument("--clips", type=Path, help="WAV folder (default data/clips)")
    a = ap.parse_args(argv)
    run(a.encoder, a.no_stream, a.batch, a.subdir, meta=a.meta, clips=a.clips)


if __name__ == "__main__":
    cli()
