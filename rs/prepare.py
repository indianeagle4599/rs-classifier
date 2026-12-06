"""Build the multilingual read vs spontaneous sample from IndicVoices parquet shards.

Decisions are in docs (data_card.md). Writes data/meta.csv and 16 kHz clips under data/clips/.
"""
import functools
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold

from rs import LANGS
from rs.encoders import write_clip
from rs.paths import CLIPS, META, RAW

print = functools.partial(print, flush=True)
N_PER_CLASS = 550
MAX_PER_SPK = 4
N_CONV_PROBE = 60
MIN_DUR, MAX_DUR = 1.5, 15.0
COLS = ["speaker_id", "scenario", "task_name", "duration", "gender", "age_group", "area", "state", "text"]


def prompt_type(task):
    t = str(task).lower()
    if "keyword" in t:
        return "keywords"
    if "wikipedia" in t or "sentence" in t:
        return "sentences"
    return "commands"


def main(out_meta=None, raw=None, clips=None):
    out_meta = Path(out_meta or META)
    raw = Path(raw or RAW)
    clips = Path(clips or CLIPS)
    clips.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    log, all_sel = [], []
    for lang in LANGS:
        shards = sorted(str(p) for p in raw.glob(f"{lang}_train-*.parquet"))
        if not shards:
            sys.exit(f"missing shards for {lang} in {raw}; run python get_data.py")
        parts = []
        for s in shards:
            d = pq.read_table(s, columns=COLS).to_pandas()
            d["shard"], d["row"] = s, np.arange(len(d))
            parts.append(d)
        m = pd.concat(parts, ignore_index=True)
        m["lang"] = lang
        m["prompt_type"] = np.where(m.scenario == "Read", m.task_name.map(prompt_type), "spontaneous")
        n0 = m.scenario.value_counts().to_dict()
        read = m[(m.scenario == "Read") & (m.prompt_type != "keywords")]
        read = read[read.duration.between(MIN_DUR, MAX_DUR)]
        ext = m[(m.scenario == "Extempore") & m.duration.between(MIN_DUR, MAX_DUR)]
        read = read.sample(frac=1, random_state=0).groupby("speaker_id").head(MAX_PER_SPK).head(N_PER_CLASS)
        ext = ext.sample(frac=1, random_state=0).groupby("speaker_id").head(MAX_PER_SPK)
        bins = np.arange(0, MAX_DUR + 0.5, 0.5)
        rb, eb = np.digitize(read.duration, bins), np.digitize(ext.duration, bins)
        ext_sel = pd.concat([ext[eb == b].head((rb == b).sum()) for b in np.unique(rb)])
        sel = pd.concat([read, ext_sel])
        sel["label"] = (sel.scenario == "Read").astype(int)
        folds = np.zeros(len(sel), int)
        for k, (_, idx) in enumerate(StratifiedGroupKFold(7, shuffle=True, random_state=0).split(sel, sel.label, sel.speaker_id)):
            folds[idx] = k
        sel["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
        conv = m[(m.scenario == "Conversation") & m.duration.between(MIN_DUR, MAX_DUR)]
        conv = conv[~conv.speaker_id.isin(sel[sel.split != "test"].speaker_id)].sample(min(N_CONV_PROBE, len(conv)), random_state=0)
        conv = conv.assign(label=0, split="probe_conversation")
        sel = pd.concat([sel, conv])
        log.append({
            "lang": lang, "pool_read": n0.get("Read", 0), "pool_extempore": n0.get("Extempore", 0),
            "read_after_dropping_keywords_and_len": int(len(m[(m.scenario == "Read") & (m.prompt_type != "keywords") & m.duration.between(MIN_DUR, MAX_DUR)])),
            "kept_read": int((sel.label == 1).sum()),
            "kept_spont": int(((sel.label == 0) & (sel.split != "probe_conversation")).sum()),
        })
        print(lang, log[-1])
        all_sel.append(sel)

    sel = pd.concat(all_sel, ignore_index=True)
    sel["clip_id"] = [f"{l[:2]}{i:05d}" for i, l in enumerate(sel.lang)]
    sel["wav"] = ""
    for s, sub in sel.groupby("shard"):
        pf = pq.ParquetFile(s)
        starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
        cg, tab = -1, None
        for i, r in sub.sort_values("row").iterrows():
            g = int(np.searchsorted(starts, r.row, side="right") - 1)
            if g != cg:
                tab, cg = pf.read_row_group(g, columns=["audio"]).column("audio"), g
            y, sr = sf.read(io.BytesIO(tab[int(r.row - starts[g])].as_py()["bytes"]), dtype="float32")
            p = clips / f"{r.clip_id}.wav"
            write_clip(p, y, sr)
            sel.at[i, "wav"] = p.name
        print("decoded", Path(s).name, len(sub))

    sel.drop(columns=["shard", "row"]).to_csv(out_meta, index=False)
    pd.DataFrame(log).to_csv(out_meta.parent / "selection_log.csv", index=False)
    main_rows = sel[sel.split != "probe_conversation"]
    for lang, g in main_rows.groupby("lang"):
        sp = {s: set(g[g.split == s].speaker_id) for s in ("train", "val", "test")}
        print(lang, "speaker overlap:", len(sp["train"] & sp["val"]), len(sp["train"] & sp["test"]), len(sp["val"] & sp["test"]))
    print(main_rows.groupby(["lang", "split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
