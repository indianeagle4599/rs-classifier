# Read vs spontaneous speech

Short report: [report.pdf](report.pdf). Full walkthrough: [notebook](notebooks/rs_classifier.ipynb).

Can a frozen speech encoder plus a small logistic **head** tell **read** from **spontaneous** speech on **new speakers**, fast enough to deploy? And does it still work when language and recording setup both change?

**K** Kannada, **T** Telugu, **H** Hindi, **F** French. **KTH** = pooled Indic. **KTHF** = Indic + French.

A **head** is the logistic regression on top of frozen features. **AUROC** is how well it ranks read above spontaneous (1 is perfect, 0.5 is chance). **RTF** is processing time divided by audio duration (below 1 is faster than real time). Speakers in test never appear in train. XLS-R 300M is a multilingual encoder pretrained on about 436k hours in 128 languages, including Kannada, Telugu, Hindi and French.

| Train → test | AUROC | Accuracy |
|---|---:|---:|
| XLS-R KTH → Indic | 0.969 | 0.911 |
| XLS-R KTH → French | 0.829 | 0.618 |
| XLS-R F → French | 0.973 | 0.906 |
| XLS-R KTHF → French | 0.967 | 0.912 |

KTHF leaves Indic essentially unchanged. On KTH Indic, a confident call (p ≥ 0.8 or ≤ 0.2, no later flip) comes at **2.49 s ± 2.94 s** for 82.9% of clips; accuracy is **0.863 at 5 s**, **0.890 at 8 s**, **0.911 at clip end**. That mean±SD is not a live stopping rule. XLS-R CPU RTF is ~0.11 at 5 s and ~0.09 on the full clip; GPU is ~0.004 (about 250 times faster than real time) on an Intel Core i7-14700HX / RTX 4060 Laptop GPU.

**Recommendation.** The XLS-R model trained on Kannada, Telugu and Hindi together (KTH) works best and is the most viable for Indic. Add French data (F or KTHF) only if French is needed. To deploy it would need a streaming wrapper that scores growing windows and stops once confident, and a decision threshold calibrated on a small labelled set from the target domain. The acoustic model is a simple baseline and is far weaker (KTH Indic AUROC 0.728 and accuracy 0.668, against 0.969 and 0.911 for XLS-R).

**Limits.** All four languages here are in XLS-R pretraining, so results on languages the encoder never saw are untested. English is also untested in this study, and so are 180 held-out Indic conversation clips.

Walkthrough (saved numbers only): [`notebooks/rs_classifier.ipynb`](notebooks/rs_classifier.ipynb). Sampling decisions: [`data_card.md`](data_card.md). The notebook is the full walkthrough behind this summary; `rs/` is the code used to rebuild it.

Licences: **KTH** heads use AI4Bharat IndicVoices (**CC-BY 4.0**). **F** and **KTHF** heads use PFC (non-commercial research; cite Durand, Laks & Lyche, 2002). Do not commit `data/pfc/` audio.

## Run the notebook (published results)

1. `conda env create -f environment.yml` (once), then `conda activate rs-classifier`. Tested: Python 3.12, scikit-learn 1.9.1, joblib 1.6.0, PyTorch 2.14.1+cu126. CPU: `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu` then `pip install -r requirements.txt`.
2. Open `notebooks/rs_classifier.ipynb` and Run All. A few minutes; no downloads. It reads tracked `data/meta.csv`, `data/pfc_windows.csv`, and `outputs/` (heads, scores, timing). French playback is optional and needs a local `data/pfc/clips/` checkout. Indic example WAVs are in `notebooks/examples/`.

## Predict one clip

No training data or feature caches. Default head is XLS-R **KTH**. The first XLS-R run downloads `facebook/wav2vec2-xls-r-300m` at revision `1a640f32ac3e39899438a2931f9924c02f080a54`. Acoustic needs no download.

```
python -m rs.predict path/to/clip.wav
python -m rs.predict path/to/clip.wav --model KTH
python -m rs.predict path/to/clip.wav --model F
python -m rs.predict path/to/clip.wav --model KTHF
python -m rs.predict path/to/clip.wav --model acoustic
python -m rs.predict path/to/clip.wav --cpu
```

Prints the label and `P(read)` at threshold 0.5. **F** and **KTHF** need a PFC-trained head (non-commercial).

## Rebuild the numbers (download, embed, train)

Open Anaconda Prompt in this folder, activate `rs-classifier`, then either `python run_all.py` (steps 3 to 5) or the same steps one by one.

Indic clips come from an unofficial public 16 kHz copy of IndicVoices (`tinisoft/indicvoices-multilang-16k-random-customsplit`; no token). `python get_data.py` checks that the rebuilt sample matches the shipped `data/meta.csv`. `--official` needs `HF_TOKEN` (accept the dataset terms first) and writes a different sample to `data/meta_official.csv`; those numbers will not match this report.

French windows are cut from original speaker×task WAVs on **ORTOLANG** (`https://repository.ortolang.fr/api/content/pfc/v1/`; project site http://www.projet-pfc.net). `python -m rs.prepare_pfc` uses the tracked list `data/pfc_windows.csv`. Non-commercial; writes gitignored `data/pfc/`. There is no zip of our clips to fetch.

Disk: ~4.5 GB Indic plus French. After clips are local, a full GPU run (embed + eval + timing) is on the order of an hour on the tested RTX 4060 laptop; XLS-R embed on CPU is many hours. Acoustic embed is minutes. `python -m rs.embed` falls back to batch 1 on GPU out-of-memory.

1. Indic clips: `python get_data.py` (~4.5 GB into `data/raw/`; skip if `data/clips/` is already filled).
2. French windows: `python -m rs.prepare_pfc`.
3. Features (explicit paths; caches are reused only if clip IDs, splits, WAV fingerprints, preprocess, prefixes, and encoder revision match):
   - `python -m rs.embed --encoder acoustic`
   - `python -m rs.embed --encoder xlsr300m`
   - `python -m rs.embed --encoder acoustic --meta data/pfc/meta.csv --clips data/pfc/clips --subdir pfc`
   - `python -m rs.embed --encoder xlsr300m --meta data/pfc/meta.csv --clips data/pfc/clips --subdir pfc`
4. `python -m rs.cross_eval` (add `--refit` to rebuild every head). Predictions are rewritten if the joblib is newer than the saved scores.
5. `python -m rs.timing`

`python run_all.py --skip-embed` reuses verified caches. `--skip-eval` / `--skip-timing` skip those stages. Same entry point: `python -m rs`.

Credit: AI4Bharat IndicVoices (CC-BY-4.0). French: Durand, Laks & Lyche (2002), http://www.projet-pfc.net.
