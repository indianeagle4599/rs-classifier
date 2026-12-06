"""Score one WAV with a shipped head. No training data or feature caches.

  python -m rs.predict path/to/clip.wav
  python -m rs.predict path/to/clip.wav --model KTH
  python -m rs.predict path/to/clip.wav --model F
  python -m rs.predict path/to/clip.wav --model KTHF
  python -m rs.predict path/to/clip.wav --model acoustic
  python -m rs.predict path/to/clip.wav --cpu

Default is XLS-R KTH. First XLS-R use downloads facebook/wav2vec2-xls-r-300m at the
pinned revision. Acoustic needs no download. Threshold is 0.5.
"""
import argparse
import json

import joblib
import numpy as np

from rs import SET_NAME
from rs.encoders import get_encoder, load_raw, preprocess
from rs.paths import MODELS

THR = 0.5
HEADS = {
    "KTH": ("xlsr300m", "abc"),
    "F": ("xlsr300m", "d"),
    "KTHF": ("xlsr300m", "abcd"),
    "acoustic": ("acoustic", "abc"),
}


def score(path, model="KTH", cpu=False):
    if model not in HEADS:
        raise SystemExit(f"unknown model {model}; choose from {sorted(HEADS)}")
    enc_name, train_key = HEADS[model]
    job = MODELS / f"{enc_name}_{train_key}.joblib"
    if not job.exists():
        raise SystemExit(f"missing head {job}")
    if cpu:
        import rs.encoders as E
        E.FORCE_CPU = True
    y = preprocess(load_raw(path))
    feat = np.asarray(get_encoder(enc_name).embed(y), dtype=np.float32)
    bundle = joblib.load(job)
    layer = bundle.get("layer")
    x = feat if feat.ndim == 1 else feat[int(layer)]
    p = float(bundle["model"].predict_proba(x.reshape(1, -1))[0, 1])
    label = "read" if p >= THR else "spontaneous"
    return {
        "wav": str(path), "model": model, "encoder": enc_name,
        "train_set": SET_NAME.get(train_key, train_key),
        "layer": layer, "threshold": THR, "p_read": p, "label": label,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read vs spontaneous: score one WAV.")
    ap.add_argument("wav")
    ap.add_argument("--model", default="KTH", choices=sorted(HEADS),
                    help="shipped head (default XLS-R KTH)")
    ap.add_argument("--cpu", action="store_true", help="run the encoder on CPU")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rec = score(a.wav, a.model, cpu=a.cpu)
    if a.json:
        print(json.dumps(rec, indent=1))
        return
    print(f"{rec['label']}  P(read)={rec['p_read']:.3f}  model={rec['model']}  threshold={rec['threshold']}")


if __name__ == "__main__":
    main()
