"""Download IndicVoices parquet shards and rebuild the sample (same seed as rs.prepare).

Default (no token): public copy tinisoft/indicvoices-multilang-16k-random-customsplit
  (unofficial 16 kHz copy of AI4Bharat IndicVoices, CC-BY-4.0). About 4.5 GB.
--official: ai4bharat/IndicVoices with HF_TOKEN (accept dataset terms first). Writes a NEW
  sample to data/meta_official.csv; results will not match the shipped ones.

Usage: python get_data.py            or   python get_data.py --official --official-shards 8
"""
import argparse
import functools
import os
import shutil

import pandas as pd
from huggingface_hub import hf_hub_download

from rs import LANG_SHARDS
from rs.paths import DATA, META, RAW

print = functools.partial(print, flush=True)
COPY = "tinisoft/indicvoices-multilang-16k-random-customsplit"
OFFICIAL = "ai4bharat/IndicVoices"
OFFICIAL_TOTAL = {"kannada": 88, "telugu": 61, "hindi": 82}


def download_copy(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for lang, n in LANG_SHARDS.items():
        for i in range(n):
            dst = raw / f"{lang}_train-{i:05d}.parquet"
            if dst.exists():
                continue
            print(f"downloading {lang} file {i + 1}/{n} ...")
            shutil.copyfile(
                hf_hub_download(COPY, f"data/{lang}_train-{i:05d}-of-{n:05d}.parquet", repo_type="dataset"),
                dst,
            )


def download_official(raw, k):
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("--official needs HF_TOKEN in the environment")
    raw.mkdir(parents=True, exist_ok=True)
    for lang, tot in OFFICIAL_TOTAL.items():
        for i in range(k):
            dst = raw / f"{lang}_train-{i:05d}.parquet"
            if dst.exists():
                continue
            print(f"downloading official {lang} file {i + 1}/{k} ...")
            shutil.copyfile(
                hf_hub_download(OFFICIAL, f"{lang}/train-{i:05d}-of-{tot:05d}.parquet", repo_type="dataset", token=tok),
                dst,
            )


def main(argv=None):
    from rs.prepare import main as prepare_main

    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--official-shards", type=int, default=8)
    a = ap.parse_args(argv)
    if a.official:
        raw = DATA / "official" / "raw"
        clips = DATA / "official" / "clips"
        download_official(raw, a.official_shards)
        prepare_main(META.with_name("meta_official.csv"), raw=raw, clips=clips)
        print("official sample written to data/meta_official.csv (set RS_META and RS_WAV to use it)")
        return
    download_copy(RAW)
    shipped = pd.read_csv(META) if META.exists() else None
    out = META.with_name("meta_rebuilt.csv")
    prepare_main(out)
    if shipped is not None:
        new = pd.read_csv(out)
        key = ["clip_id", "lang", "speaker_id", "split", "label", "text"]
        same = len(shipped[key].astype(str).merge(new[key].astype(str), on=key))
        ok = " - OK" if same == len(shipped) else " - MISMATCH, see data/meta_rebuilt.csv"
        print(f"check vs shipped sample: {same}/{len(shipped)} clips identical{ok}")


if __name__ == "__main__":
    main()
