"""Prefix accuracy, retrospective confident-call time, and RTF."""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from rs.embed import PREFIXES
from rs.encoders import SR, device, get_encoder, load_raw, preprocess
from rs.evaluate import auc
from rs.paths import CACHE, DATA, MODELS, OUT, ROOT

print = __import__("functools").partial(print, flush=True)
THR, N_RTF, N_REPEATS, N_THREADS, REST_S_XLSR_CPU = 0.8, 100, 3, 8, 90  # rest: laptop XLS-R CPU throttles if 5/8/full run back-to-back
HARDWARE = {
    "cpu": "Intel Core i7-14700HX",
    "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
}


def _pin_threads():
    import os
    os.environ["OMP_NUM_THREADS"] = str(N_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(N_THREADS)
    import torch
    torch.set_num_threads(N_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def pack(enc, kind):
    if kind == "indic":
        meta, root, clips = pd.read_csv(ROOT / "data" / "meta.csv"), CACHE / enc, ROOT / "data" / "clips"
    else:
        meta, root, clips = pd.read_csv(DATA / "pfc" / "meta.csv"), CACHE / enc / "pfc", DATA / "pfc" / "clips"
    return meta.reset_index(drop=True), np.load(root / "full.npy").astype(np.float32), np.load(root / "prefix.npy").astype(np.float32), clips


def probs_of(model, F, P, te, layer):
    if F.ndim == 2:
        full = model.predict_proba(F[te])[:, 1]
        pref = np.stack([model.predict_proba(P[:, k])[:, 1] for k in range(P.shape[1])], 1)
    else:
        full = model.predict_proba(F[te, layer])[:, 1]
        pref = np.stack([model.predict_proba(P[:, k, layer])[:, 1] for k in range(P.shape[1])], 1)
    return np.concatenate([pref, full[:, None]], 1)


def _acc_at(times, acc, mark):
    for t, a in zip(times, acc):
        if t == mark:
            return a
    return None


def stream(bundle, meta, F, P, langs):
    te = (meta.split == "test").values
    test = meta[te].reset_index(drop=True)
    times = PREFIXES + ["full"]
    pp_all = probs_of(bundle["model"], F, P, te, bundle["layer"])
    out = {}
    for L in langs:
        msk = np.ones(len(test), bool) if L in ("french", "all") else (test.lang == L).values
        yy, pp, dur = test.label.values[msk], pp_all[msk], test.duration.values[msk]
        xs = [float(t) if t != "full" else round(float(dur.mean()), 2) for t in times]
        acc = [round(accuracy_score(yy, pp[:, k] >= 0.5), 3) for k in range(len(times))]
        au = [round(auc(yy, pp[:, k]), 3) for k in range(len(times))]
        dec = []
        for i in range(len(yy)):
            side = np.where(pp[i] >= THR, 1, np.where(pp[i] <= 1 - THR, 0, -1))
            hit = None
            for k, t in enumerate(times):
                if side[k] >= 0 and np.all(side[k:] == side[k]):
                    hit = float(dur[i] if t == "full" else min(float(t), dur[i]))
                    break
            dec.append(hit)
        decided = [d for d in dec if d is not None]
        mean_c = float(np.mean(decided)) if decided else None
        med_c = float(np.median(decided)) if decided else None
        sd_c = float(np.std(decided, ddof=0)) if decided else None
        cov = round(float(np.mean([d is not None for d in dec])), 3)
        out[str(L)] = {
            "acc": acc, "auroc": au, "times_s": xs,
            "acc_at_5s": _acc_at(times, acc, 5),
            "acc_at_8s": _acc_at(times, acc, 8),
            "acc_at_clip_end": acc[-1],
            "mean_time_to_confident_s": None if mean_c is None else round(mean_c, 2),
            "median_time_to_confident_s": None if med_c is None else round(med_c, 2),
            "std_time_to_confident_s": None if sd_c is None else round(sd_c, 2),
            "confident_call_coverage": cov,
            "decided_pct": cov,
            "mean_clip_duration_s": round(float(dur.mean()), 2),
        }
    return out


def rtf(enc_name, cuts, gpu):
    import rs.encoders as E
    _pin_threads()
    mi, _, _, ci = pack("acoustic", "indic")
    mf, _, _, cf = pack("acoustic", "french")
    ti = mi[mi.split == "test"].sample(N_RTF // 2, random_state=0)
    tf = mf[mf.split == "test"].sample(N_RTF // 2, random_state=0)
    paths = [(ci / w, d) for w, d in zip(ti.wav, ti.duration)] + [(cf / w, d) for w, d in zip(tf.wav, tf.duration)]
    orig = E.device
    if not gpu:
        E.device = lambda: "cpu"
    enc = get_encoder(enc_name)

    def once(cut):
        t0, secs = time.perf_counter(), 0.0
        for p, d in paths:
            y = load_raw(p)
            if cut is not None:
                y = y[: int(cut * SR)]
            enc.embed(preprocess(y))
            secs += float(d if cut is None else min(cut, d))
        return (time.perf_counter() - t0) / max(secs, 1e-6)

    rest = REST_S_XLSR_CPU if (enc_name == "xlsr300m" and not gpu) else 0
    out = {
        "n": len(paths), "gpu": gpu, "warmup": True, "repeats": N_REPEATS,
        "torch_num_threads": N_THREADS, "rest_s_between_cuts": rest, "input_s": {},
    }
    labels = {5: "5s", 8: "8s", None: "full"}
    for i, cut in enumerate(cuts):
        if i and rest:
            time.sleep(rest)
        lab = labels[cut]
        once(cut)  # untimed warm-up of this length
        vals = [once(cut) for _ in range(N_REPEATS)]
        out[lab] = round(float(np.median(vals)), 4)
        out[f"{lab}_min"] = round(float(min(vals)), 4)
        out[f"{lab}_max"] = round(float(max(vals)), 4)
        out[f"{lab}_runs"] = [round(float(v), 4) for v in vals]
        out["input_s"][lab] = cut
        print(f"RTF {enc_name} {'gpu' if gpu else 'cpu'} {lab} median={out[lab]} min={out[f'{lab}_min']} max={out[f'{lab}_max']} runs={out[f'{lab}_runs']}")
    E.device = orig
    return out


def main():
    out = {"hardware": HARDWARE}
    for enc in ("acoustic", "xlsr300m"):
        out[enc] = {}
        b_abc = joblib.load(MODELS / f"{enc}_abc.joblib")
        b_d = joblib.load(MODELS / f"{enc}_d.joblib")
        b_abcd = joblib.load(MODELS / f"{enc}_abcd.joblib")
        mi, Fi, Pi, _ = pack(enc, "indic")
        mf, Ff, Pf, _ = pack(enc, "french")
        out[enc]["abc"] = stream(b_abc, mi, Fi, Pi, ["kannada", "telugu", "hindi", "all"])
        out[enc]["d"] = stream(b_d, mf, Ff, Pf, ["french"])
        out[enc]["abcd"] = {
            "indic": stream(b_abcd, mi, Fi, Pi, ["kannada", "telugu", "hindi", "all"]),
            "french": stream(b_abcd, mf, Ff, Pf, ["french"]),
        }
    speed = {}
    for enc in ("acoustic", "xlsr300m"):
        speed[enc] = {"cpu": rtf(enc, [5, 8, None], False)}
        if enc == "xlsr300m" and device() == "cuda":
            speed[enc]["gpu"] = rtf(enc, [5, 8, None], True)
        speed[enc]["live_on_laptop_cpu"] = speed[enc]["cpu"]["full"] < 1.0
    out["speed"] = speed
    (OUT / "timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"hardware": HARDWARE, "speed": speed, "abc_xlsr_all": out["xlsr300m"]["abc"]["all"]}, indent=1))


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(
        description="Prefix accuracy, retrospective confident-call time, and RTF."
    ).parse_args()
    main()
