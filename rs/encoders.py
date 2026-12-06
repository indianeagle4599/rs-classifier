"""Plug-in encoders. Each turns a 16 kHz mono clip into features.

Add one with @register("name") then:  python run_all.py --encoders name
embed() returns a vector (D,) or, for layer-wise models, (layers, D).
The harness picks the best layer on the validation set.
"""
from contextlib import nullcontext
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 16000
REGISTRY = {}
FORCE_CPU = False
XLSR_ID = "facebook/wav2vec2-xls-r-300m"
XLSR_REV = "1a640f32ac3e39899438a2931f9924c02f080a54"


def register(name):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


def get_encoder(name):
    if name not in REGISTRY:
        raise SystemExit(f"unknown encoder {name}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name]()


def preprocess(y):
    """Same for training, eval, streaming and scoring. Uses only the samples given (causal)."""
    t, _ = librosa.effects.trim(y, top_db=35)
    if len(t) >= SR // 4:
        y = t
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    return (y * (0.05 / rms)).astype(np.float32)


def load_raw(path):
    """Load a clip as 16 kHz mono float32. Accepts .wav or .flac (falls back to the other suffix)."""
    p = Path(path)
    if not p.exists():
        alt = p.with_suffix(".flac" if p.suffix == ".wav" else ".wav")
        p = alt if alt.exists() else p
    try:
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:
        y, sr = librosa.load(str(p), sr=None, mono=True)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float32)


def write_clip(path, y, sr=SR):
    """Write mono 16 kHz 16-bit PCM WAV (same path for Indic and French)."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, SR, subtype="PCM_16")


def assert_clip_format(paths):
    """Every clip must be 16 kHz mono WAV PCM_16. Raises SystemExit on the first mismatch."""
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise SystemExit(f"missing clip: {p}")
        info = sf.info(str(p))
        ok = (info.format == "WAV" and info.subtype == "PCM_16"
              and info.samplerate == SR and info.channels == 1)
        if not ok:
            raise SystemExit(
                f"bad format {p}: format={info.format} subtype={info.subtype} "
                f"sr={info.samplerate} ch={info.channels}; want WAV PCM_16 {SR} Hz mono"
            )
    print(f"format ok: {len(list(paths))} clips, WAV PCM_16 {SR} Hz mono")


def device():
    """'cuda' when an NVIDIA GPU is usable, otherwise 'cpu'."""
    if FORCE_CPU:
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Encoder:
    layerwise = False
    uses_gpu = False

    def embed(self, wav, sr=SR):
        raise NotImplementedError

    def embed_batch(self, wavs, sr=SR):
        return [self.embed(w, sr) for w in wavs]


CUE_NAMES = [
    "pause_ratio", "pauses_per_sec", "mean_pause_s",
    "speech_rate_onsets_per_s", "pitch_var_semitones", "energy_var_db",
]


def cues(y):
    hop = 160  # 10 ms frames
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    speech = db > (db.max() - 30)
    runs, cur = [], 0
    for s in speech:  # pauses = silent runs of at least 150 ms inside the clip
        if not s:
            cur += 1
        else:
            if cur >= 15:
                runs.append(cur)
            cur = 0
    dur = len(y) / SR
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=hop)
    n = min(len(f0), len(speech))
    f0v = f0[:n][speech[:n]]
    st = 12 * np.log2(f0v / np.median(f0v)) if len(f0v) > 2 else np.zeros(3)
    on = librosa.onset.onset_detect(y=y, sr=SR, hop_length=hop)
    speech_s = max(speech.sum() / 100, 0.1)
    return np.nan_to_num(np.array([
        sum(runs) / max(len(speech), 1), len(runs) / dur, (np.mean(runs) / 100 if runs else 0.0),
        len(on) / speech_s, st.std(), db[speech].std(),
    ], dtype=np.float32))


@register("acoustic")
class AcousticEncoder(Encoder):
    """Cues + MFCC statistics. Cheap, no neural network. Clip length is NOT a feature."""

    def embed(self, wav, sr=SR):
        mfcc = librosa.feature.mfcc(y=wav, sr=SR, n_mfcc=13, hop_length=160)
        width = min(9, mfcc.shape[1] // 2 * 2 - 1)
        d = librosa.feature.delta(mfcc, width=width) if mfcc.shape[1] >= 3 else np.zeros_like(mfcc)
        return np.concatenate([cues(wav), mfcc.mean(1), mfcc.std(1), d.std(1)]).astype(np.float32)


class HFEncoder(Encoder):
    """Any Hugging Face speech SSL model: mean-pooled hidden states from every layer."""
    layerwise = True
    uses_gpu = True
    model_id = None

    def __init__(self):
        import os
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        rev = getattr(self, "revision", None)
        home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        snap = home / "hub" / ("models--" + str(self.model_id).replace("/", "--")) / "snapshots" / (rev or "main")
        cached = snap.is_dir() and any(snap.iterdir())
        if cached:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        else:
            print(f"downloading {self.model_id} @ {rev or 'default'}")
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        from transformers.utils import logging as tlog
        tlog.set_verbosity_error()
        try:
            from transformers.utils.logging import disable_progress_bar
            disable_progress_bar()
        except Exception:
            pass
        self.torch = torch
        self.dev = device()
        # fp16 on GPU: fp32 hidden states of XLS-R 300M fill an 8 GB laptop GPU and stall (WDDM paging).
        self.fp16 = self.dev == "cuda"
        dtype = torch.float16 if self.fp16 else torch.float32
        extra = {"local_files_only": cached}
        if rev:
            extra["revision"] = rev
        self.fe = AutoFeatureExtractor.from_pretrained(self.model_id, **extra)
        try:
            model = AutoModel.from_pretrained(self.model_id, dtype=dtype, **extra)
        except TypeError:
            model = AutoModel.from_pretrained(self.model_id, torch_dtype=dtype, **extra)
        self.model = model.eval().to(self.dev)
        self.can_batch = bool(getattr(self.fe, "return_attention_mask", False))

    def embed(self, wav, sr=SR):
        return self.embed_batch([wav], sr)[0]

    def embed_batch(self, wavs, sr=SR):
        torch = self.torch
        wavs = [np.pad(w, (0, max(0, SR // 2 - len(w)))) for w in wavs]
        if len(wavs) > 1 and not self.can_batch:
            return [self.embed_batch([w])[0] for w in wavs]
        amp = torch.autocast("cuda", dtype=torch.float16) if self.fp16 else nullcontext()
        with torch.inference_mode(), amp:
            x = self.fe(wavs, sampling_rate=SR, return_tensors="pt", padding=True,
                        return_attention_mask=self.can_batch)
            iv = x["input_values"].to(self.dev)
            am = x.get("attention_mask")
            out = self.model(iv, attention_mask=am.to(self.dev) if (am is not None and len(wavs) > 1) else None,
                             output_hidden_states=True)
            # Pool each layer on its own so we never materialise (batch, layers, frames, dim) — that 4-D
            # tensor OOMs an 8 GB laptop GPU (seen on RTX 4060 during prefix embedding).
            if len(wavs) > 1:
                n = self.model._get_feat_extract_output_lengths(torch.tensor([len(w) for w in wavs]))
                n_frames = out.hidden_states[0].shape[1]
                mask = (torch.arange(n_frames)[None, :] < n[:, None]).to(out.hidden_states[0].dtype).to(self.dev)
                wsum = mask.sum(1).clamp(min=1).to(out.hidden_states[0].dtype)
                pooled = torch.stack([(h * mask[:, :, None]).sum(1) / wsum[:, None] for h in out.hidden_states], 1)
            else:
                pooled = torch.stack([h.mean(1) for h in out.hidden_states], 1)
            return list(pooled.float().cpu().numpy())


@register("xlsr300m")
class XLSR(HFEncoder):
    model_id = XLSR_ID
    revision = XLSR_REV
