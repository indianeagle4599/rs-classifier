# Data card: multilingual read vs spontaneous (Kannada, Telugu, Hindi)

## Same-corpus rule
Read and spontaneous clips for a language must come from the **same corpus and recording setup**, and from the same speakers whenever possible. Cross-corpus pairs are only extra, caveated tests.

## Why these languages
MeDHA (TANUH's mental-health screening app) analyses spontaneous speech. Its public dashboard (mh-dashboards.tanuh.ai, data as of 4 Dec 2026, n=3,958) shows: Kannada 33%, English 32%, Telugu 19%, Tamil 10%, Hindi 3%, Marathi 2%, Malayalam <1%. We use Hindi, Kannada and Telugu from IndicVoices. **English was dropped** (see below). The source is an **ungated copy** of IndicVoices, not the official gated repo.

## Sources and licences
- **IndicVoices** by AI4Bharat (official: huggingface.co/datasets/ai4bharat/IndicVoices, licence **CC-BY-4.0**). Read and extempore speech were recorded by the same speakers on the same phone app. Every clip has a real speaker ID, a style label (`scenario`) and a prompt label (`task_name`).
- **Access:** on 5 Dec, downloading the official files with Hitesh's token returned **403 (dataset terms not accepted on his account)**. So we used an unofficial, ungated 16 kHz copy of the same data: huggingface.co/datasets/tinisoft/indicvoices-multilang-16k-random-customsplit (train part, 12,800 clips per language). The copy has no licence tag of its own, so credit and licence follow AI4Bharat (CC-BY-4.0). We checked it for real speaker IDs and both styles.
- **English: dropped.**
  - The official **Svarah** (ai4bharat/Svarah, CC-BY-4.0) also returned **403**.
  - Even with access, its published schema has **no style label and no speaker ID** (fields: audio, duration, text, gender, age group, native language, state, district, qualification, job). Read vs extempore can't be derived reliably.
  - The ungated copies have the same gap. One copy's file-name IDs give 2,938 values for 117 speakers, so they aren't speaker IDs.
  - This is a known gap: English is 32% of MeDHA users.
- **French: PFC** (Phonologie du Français Contemporain), non-commercial research; cite Durand, Laks & Lyche (2002) and http://www.projet-pfc.net. Open listing: https://repository.ortolang.fr/api/content/pfc/v1/. 170 speaker folders. `t` = read, `g`+`l` = spontaneous (conversation), drop `m`. Same speakers, field recordings. Audio is **not in git** (`data/pfc/`).

**Original source formats.** The unofficial IndicVoices copy stores each clip as **16 kHz mono FLAC (PCM_16)** inside parquet. PFC selected WAVs are mono PCM_16 at mixed rates (mostly 22.05 kHz and 44.1 kHz; also 48/32/24/16/8 kHz); we download only the speaker×task files behind the sample. Every prepared clip (Indic and French) is rewritten to the same form: **16 kHz mono WAV PCM_16**.

F and KTHF heads are trained on PFC (non-commercial research; cite Durand, Laks & Lyche, 2002). KTH heads use AI4Bharat IndicVoices (CC-BY 4.0).

## French sample (PFC)
Speaker-disjoint 70/15/15. Windows are cut only from the speaker's own TextGrid turns, with **zero overlap** with interviewer intervals (`E:`, `E1:`, `E2:`, and inline interviewer marks). Unparseable sources are skipped; there is no fallback to the whole recording. ORTOLANG's `scahd1g` WAV is empty, so that conversation file is excluded (no MP3). Within each split: max 4 windows/speaker/class, duration-matched, equal read/spontaneous counts.

| Split | Read clips / speakers | Spontaneous clips | Speakers |
|---|---|---|---|
| train | 422 | 422 | 120 |
| val | 72 | 72 | 25 |
| test | 85 | 85 | 25 |
| all | 579 | 579 | 170 |

Speaker overlap across splits: 0. Codec: original WAV (selected files only). Windows: 1,158.

## Source pool (train part of the copy)
| Language | Read: clips / hours / speakers / median length | Extempore: clips / hours / speakers / median length | Read prompt types |
|---|---|---|---|
| Kannada | 1,111 / 1.65 / 562 / 3.8 s | 7,632 / 18.5 / 867 / 8.1 s | commands 545, keywords 433, sentences 133 |
| Telugu | 1,409 / 2.79 / 730 / 4.9 s | 6,946 / 18.6 / 1,007 / 8.4 s | commands 764, keywords 477, sentences 168 |
| Hindi | 1,266 / 2.07 / 873 / 3.2 s | 5,712 / 14.4 / 1,170 / 8.3 s | commands 579, keywords 552, sentences 135 |

## What was kept or dropped, and why
| Decision | Why |
|---|---|
| Spontaneous = **extempore only**. Conversation clips are not used for training. | Conversation turns are short, two-sided phone turns, a different setting. We keep 60 per language only as a probe. |
| **Drop single-keyword reads** (about 40% of read clips) | Single isolated words aren't read speech in the usual sense, and they are trivially short. |
| Keep **command and Wikipedia-sentence reads**, with prompt type tracked | This was Hitesh's decision. Commands are most of the read data, so errors are reported by prompt type, plus a sentences-only check. |
| Clip length **1.5 to 15 s** | Too short carries little information; too long is costly on CPU. |
| **Length matching:** spontaneous clips picked to match the read length histogram (0.5 s bins) | In the raw data read clips are much shorter (3-5 s vs 8 s median), so a model could just learn length. After matching, a length-only model scores AUROC 0.46 to 0.51 (chance). |
| **At most 4 clips per speaker per class** | So a few speakers can't dominate. |
| **550 read + 550 spontaneous per language** | Hindi has only 561 usable read clips. The same cap everywhere gives equal test sizes. |
| **Speaker-disjoint 70/15/15 split** within each language | So test scores reflect new speakers. Overlap check: 0/0/0 for every language. |
| Loudness normalised, leading and trailing silence trimmed, same for every clip | This reduces mic-gain differences. |

## Sample used
| Language | Read: clips / hours / speakers | Spontaneous: clips / hours / speakers | Median length (read / spont) | Read prompt types | Test clips (read + spont) / test speakers | Speakers with both styles |
|---|---|---|---|---|---|---|
| Kannada | 550 / 1.11 / 365 | 550 / 1.11 / 386 | 6.6 / 6.7 s | commands 442, sentences 108 | 80 + 78 / 56 + 58 | 147 |
| Telugu | 550 / 1.14 / 416 | 550 / 1.14 / 418 | 7.2 / 7.1 s | commands 452, sentences 98 | 79 + 78 / 61 + 61 | 172 |
| Hindi | 550 / 1.14 / 445 | 550 / 1.14 / 429 | 7.1 / 7.1 s | commands 427, sentences 123 | 79 + 79 / 65 + 62 | 114 |

Female share: Kannada 58-59%, Telugu 53-55%, Hindi 44-45% (similar in both classes).

Duration histograms and split counts are in `notebooks/rs_classifier.ipynb`.

## Known confounds and limits
- **Prompt type:** about 80% of read clips are voice-assistant style commands (e.g. shopping or payment requests). A model can partly learn "command-like vs free talk". Only 14-17 sentence reads per language are in each test set, so the sentences-only check has wide intervals.
- **Length:** handled by matching (see above). However, matching selects the shorter spontaneous clips, which may be slightly different from typical spontaneous speech.
- **Channel:** both styles come from the same app and the same pool of speakers, but recording conditions vary a lot between people (phone, noise). This is raw IndicVoices audio, not the cleaned IndicVoices-R release.
- **Segmentation:** clips are transcriber-cut segments, so long pauses at the segment edges are removed. Pause cues therefore under-measure pausing.
- **Unofficial copy:** we have not checked it row by row against the official release.
- **Sample size:** about 158 test clips per language, so 95% intervals are about ±0.07 AUROC.
