"""Download original PFC WAVs for selected sources and recut interviewer-free windows."""
import argparse
import json
import re
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
import soundfile as sf

from rs.encoders import assert_clip_format, write_clip
from rs.paths import DATA, ROOT

print = __import__("functools").partial(print, flush=True)
BASE = "https://repository.ortolang.fr/api/content/pfc/v1"
PFC, RAW, CLIPS = DATA / "pfc", DATA / "pfc" / "raw", DATA / "pfc" / "clips"
WINDOWS = DATA / "pfc_windows.csv"
MIN_DUR, MAX_DUR, WIN, MAX_PER = 1.5, 15.0, 8.0, 4
SKIP_SOURCES = {("scahd1", "g")}
CTX = ssl.create_default_context(cafile=certifi.where())
ENQ = re.compile(r"^\s*E\d*\s*:", re.I)
INLINE_ENQ = re.compile(r"<\s*E\d*\s*:", re.I)
ITEM = re.compile(r"(?ms)^\s*item\s+\[(\d+)\]:\s*(.*?)(?=^\s*item\s+\[\d+\]:|\Z)")
INTERVAL = re.compile(
    r'(?ms)^\s*intervals\s*\[\d+\]:\s*xmin\s*=\s*(\S+)\s*xmax\s*=\s*(\S+)\s*text\s*=\s*"(.*?)"'
)


def get(url, dest, retries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if dest.exists():
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    last = None
    for _ in range(retries):
        try:
            if part.exists():
                part.unlink()
            req = urllib.request.Request(url, headers={"User-Agent": "rs-classifier"})
            with urllib.request.urlopen(req, timeout=180, context=CTX) as r, open(part, "wb") as f:
                f.write(r.read())
            if part.stat().st_size == 0:
                part.unlink(missing_ok=True)
                raise OSError(f"0-byte download {dest}")
            part.replace(dest)
            return dest
        except Exception as e:
            last = e
            part.unlink(missing_ok=True)
    raise last


def fetch_one(spk, task, ext):
    if (spk, task) in SKIP_SOURCES:
        return None
    dest = RAW / spk / f"{spk}{task}_anon.{ext}"
    try:
        return get(f"{BASE}/{spk}/{spk}{task}_anon.{ext}", dest)
    except Exception as e:
        print("skip", spk, task, ext, type(e).__name__)
        return None


def read_textgrid(path):
    b = Path(path).read_bytes()
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return b.decode("utf-16")
    if b.startswith((b"\xc3\xbe\xc3\xbf", b"\xc3\xbf\xc3\xbe")):
        return b.decode("utf-8").encode("latin1").decode("utf-16")
    if b.startswith(b"\xef\xbb\xbf"):
        return b.decode("utf-8-sig")
    for enc in ("utf-8", "cp1252"):
        try:
            t = b.decode(enc)
            if "xmin" in t or "File type" in t:
                return t
        except UnicodeError:
            continue
    raise ValueError(f"cannot decode TextGrid {path}")


def first_interval_tier(text):
    items = ITEM.findall(text)
    if not items:
        raise ValueError("no item blocks")
    for _, body in items:
        ints = INTERVAL.findall(body)
        if ints:
            return [(float(a), float(b), tx) for a, b, tx in ints]
    raise ValueError("no intervals")


def speaker_and_enq(intervals, dur):
    enq, speak = [], []
    for a, b, tx in intervals:
        a, b = max(0.0, a), min(float(dur), b)
        if b <= a:
            continue
        s = tx.strip()
        if not s:
            continue
        if ENQ.match(s) or INLINE_ENQ.search(s):
            enq.append((a, b))
            continue
        speak.append((a, b))
    return speak, enq


def subtract(spans, banned):
    out = []
    for a, b in spans:
        cur = a
        hits = sorted((x, y) for x, y in banned if y > a and x < b)
        for x, y in hits:
            if x > cur:
                out.append((cur, min(x, b)))
            cur = max(cur, y)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return [(x, y) for x, y in out if y - x >= MIN_DUR]


def cuts(sp):
    xs = []
    for a, b in sp:
        t = a
        while t + MIN_DUR <= b:
            e = min(t + WIN, b)
            if MIN_DUR <= e - t <= MAX_DUR:
                xs.append((t, e))
            t += WIN
    return xs


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def source_windows(spk, task):
    if (spk, task) in SKIP_SOURCES:
        raise ValueError("excluded source")
    wav = RAW / spk / f"{spk}{task}_anon.wav"
    tg = RAW / spk / f"{spk}{task}_anon.TextGrid"
    if not wav.exists() or wav.stat().st_size < 1000:
        raise ValueError("missing or empty WAV")
    if not tg.exists():
        raise ValueError("missing TextGrid")
    info = sf.info(str(wav))
    if info.frames <= 0:
        raise ValueError("empty WAV")
    speak, enq = speaker_and_enq(first_interval_tier(read_textgrid(tg)), info.duration)
    clean = subtract(speak, enq)
    wins = cuts(clean)
    for a, b in wins:
        if any(overlap(a, b, x, y) > 1e-9 for x, y in enq):
            raise ValueError("window overlaps interviewer")
        if b > info.duration + 1e-3:
            raise ValueError("window past source end")
    return wins, enq, info.duration


def speaker_splits(old):
    sp = old.groupby("speaker_id")["split"].nunique()
    if (sp != 1).any():
        raise SystemExit("a speaker appears in more than one split")
    return old.groupby("speaker_id")["split"].first().to_dict()


def select_split(df):
    read = df[df.label == 1].sample(frac=1, random_state=0).groupby("speaker_id").head(MAX_PER)
    extm = df[df.label == 0].sample(frac=1, random_state=0).groupby("speaker_id").head(MAX_PER)
    bins = np.arange(0, MAX_DUR + 0.5, 0.5)
    rb, eb = np.digitize(read.duration, bins), np.digitize(extm.duration, bins)
    parts = []
    for b in range(len(bins) + 1):
        r, e = read[rb == b], extm[eb == b]
        n = min(len(r), len(e))
        if n:
            parts.append(r.head(n))
            parts.append(e.head(n))
    if not parts:
        raise SystemExit("no balanced windows in a split")
    return pd.concat(parts)


def recut(old):
    splits = speaker_splits(old)
    skipped, rows = [], []
    pairs = []
    for spk in sorted(splits):
        folder = RAW / spk
        if not folder.exists():
            skipped.append({"speaker_id": spk, "task_name": "", "reason": "missing speaker folder"})
            continue
        for p in sorted(folder.glob("*_anon.wav")):
            task = p.name[len(spk):-len("_anon.wav")]
            if task not in ("t", "g", "l"):
                continue
            pairs.append((spk, task))
    for spk, task in pairs:
        if (spk, task) in SKIP_SOURCES:
            skipped.append({"speaker_id": spk, "task_name": task, "reason": "excluded_scahd1g"})
            continue
        try:
            wins, _, _ = source_windows(spk, task)
        except Exception as e:
            skipped.append({"speaker_id": spk, "task_name": task, "reason": str(e)})
            print("skip source", spk, task, e)
            continue
        if not wins:
            skipped.append({"speaker_id": spk, "task_name": task, "reason": "no windows"})
            continue
        lab = 1 if task == "t" else 0
        for a, b in wins:
            rows.append(dict(
                speaker_id=spk, task_name=task, label=lab, start=a, duration=b - a,
                split=splits[spk], scenario="Read" if lab else "Conversation",
                prompt_type="passage" if lab else "spontaneous", lang="french", corpus="pfc",
            ))
    cand = pd.DataFrame(rows)
    missing = set(splits) - set(cand.speaker_id)
    if missing:
        raise SystemExit(f"no windows for speakers {sorted(missing)[:10]}")
    sel = pd.concat([select_split(g) for _, g in cand.groupby("split")], ignore_index=True)
    lost = set(splits) - set(sel.speaker_id)
    if lost:
        raise SystemExit(f"duration match dropped speakers {sorted(lost)}")
    for s, g in sel.groupby("split"):
        if (g.groupby("speaker_id")["split"].transform("nunique") > 1).any():
            raise SystemExit("split leak after recut")
        n_read = int((g.label == 1).sum())
        n_sp = int((g.label == 0).sum())
        if n_read != n_sp:
            raise SystemExit(f"{s} unbalanced {n_read} vs {n_sp}")
        if int(g.groupby(["speaker_id", "label"]).size().max()) > MAX_PER:
            raise SystemExit("max-4 violated")
        a, b = set(g.speaker_id), set(sel[sel.split != s].speaker_id)
        if a & b:
            raise SystemExit(f"speaker overlap involving {s}")
    sel = sel.sort_values(["split", "speaker_id", "task_name", "start"]).reset_index(drop=True)
    sel["clip_id"] = [f"fr{i:05d}" for i in range(len(sel))]
    sel["wav"] = sel.clip_id + ".wav"
    PFC.mkdir(parents=True, exist_ok=True)
    (PFC / "skipped_sources.json").write_text(json.dumps(skipped, indent=1), encoding="utf-8")
    cols = ["clip_id", "wav", "speaker_id", "task_name", "split", "label", "start", "duration",
            "scenario", "prompt_type", "lang", "corpus"]
    return sel[cols], skipped


def download_selected(meta):
    pairs = meta[["speaker_id", "task_name"]].drop_duplicates()
    jobs = [(r.speaker_id, r.task_name, ext) for r in pairs.itertuples() for ext in ("wav", "TextGrid")]
    print("download", len(pairs), "WAV sources + TextGrids =", len(jobs), "files")
    with ThreadPoolExecutor(8) as pool:
        futs = [pool.submit(fetch_one, s, t, e) for s, t, e in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 50 == 0:
                print("downloaded", i, "/", len(jobs))
    missing = []
    for r in pairs.itertuples():
        p = RAW / r.speaker_id / f"{r.speaker_id}{r.task_name}_anon.wav"
        if not p.exists() or p.stat().st_size < 1000:
            missing.append(str(p))
    if missing:
        raise SystemExit(f"missing {len(missing)} WAVs e.g. {missing[0]}")


def _load_src(src):
    yw, sr = sf.read(str(src), dtype="float32", always_2d=False)
    if yw.ndim > 1:
        yw = yw.mean(1)
    return yw.astype(np.float32), int(sr)


def rewrite_clips(meta):
    CLIPS.mkdir(parents=True, exist_ok=True)
    keep = set(meta.wav)
    for p in CLIPS.glob("*.wav"):
        if p.name not in keep:
            p.unlink()
    meta = meta.sort_values(["speaker_id", "task_name", "start"]).reset_index(drop=True)
    cur, y, sr = None, None, None
    print("rewrite", len(meta), "clips from WAV")
    for r in meta.itertuples():
        src = RAW / r.speaker_id / f"{r.speaker_id}{r.task_name}_anon.wav"
        if str(src) != cur:
            y, sr = _load_src(src)
            cur = str(src)
        src_dur = len(y) / sr
        start, dur = float(r.start), float(r.duration)
        if start < -1e-6 or start + dur > src_dur + 1e-3:
            raise SystemExit(f"{r.clip_id} window [{start}, {start+dur}] outside source {src_dur:.3f}s")
        a = max(0, int(np.ceil(start * sr - 1e-12)))
        b = min(len(y), int(np.floor((start + dur) * sr + 1e-12)))
        if b - a < int(MIN_DUR * sr):
            raise SystemExit(f"{r.clip_id} inward snap too short")
        write_clip(CLIPS / r.wav, y[a:b], sr)
    meta.to_csv(PFC / "meta.csv", index=False)
    WINDOWS.write_text(meta.to_csv(index=False), encoding="utf-8")
    log = {
        "n": len(meta), "speakers": int(meta.speaker_id.nunique()), "codec": "wav",
        "n_sources": int(meta.groupby(["speaker_id", "task_name"]).ngroups),
        "by_split": {f"{a}_{int(b)}": int(n) for (a, b), n in meta.groupby(["split", "label"]).size().items()},
        "speakers_by_split": {s: int(meta[meta.split == s].speaker_id.nunique()) for s in ("train", "val", "test")},
        "excluded": ["scahd1g"],
    }
    (PFC / "selection_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(json.dumps(log))
    return meta


def audit_overlap(meta):
    n = 0
    for (spk, task), g in meta.groupby(["speaker_id", "task_name"]):
        _, enq, _ = source_windows(spk, task)
        for r in g.itertuples():
            a, b = float(r.start), float(r.start) + float(r.duration)
            ov = [overlap(a, b, x, y) for x, y in enq]
            if any(v > 1e-9 for v in ov):
                raise SystemExit(f"overlap {r.clip_id} {spk}{task} {max(ov):.4f}s")
            n += 1
    print(f"zero-overlap ok: {n} windows")


def check_formats():
    paths = [ROOT / "data" / "clips" / w for w in pd.read_csv(ROOT / "data" / "meta.csv").wav]
    paths += [CLIPS / w for w in pd.read_csv(PFC / "meta.csv").wav]
    assert_clip_format(paths)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args(argv)
    PFC.mkdir(parents=True, exist_ok=True)
    if a.check:
        check_formats()
        return
    old_path = PFC / "meta.csv"
    if not old_path.exists():
        raise SystemExit("need existing data/pfc/meta.csv for speaker splits")
    old = pd.read_csv(old_path)
    if a.audit:
        audit_overlap(old)
        return
    meta, skipped = recut(old)
    print("skipped sources", len(skipped))
    download_selected(meta)
    meta = rewrite_clips(meta)
    audit_overlap(meta)
    check_formats()


if __name__ == "__main__":
    main()
