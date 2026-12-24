# Handoff: data preparation for the accent-penalty paper

This document is for a collaborator, and for the coding agent working with them, who will take over
**data preparation**. It explains what the project claims, what the data must look like for the claim
to be valid, the state of each dataset, which code to read, the tasks to do, and how to check and
hand back the results. Read it fully before running anything.

Last updated: 2026-12-23. Branch: `chpc_pilot_1`. Deadline: the ACL 2027 submission (ARR) closes on
**January 4, 2027, anywhere on earth**. Data must be ready early enough to leave about 15 GPU hours for
the experiments and two days for writing.

---

## 1. What the project is about

We study automatic speech recognition (ASR) models: Whisper small, medium and large-v3, wav2vec2-large,
and VibeVoice-ASR. Everyone knows these models make more errors on accented speech. The usual
explanation is mispronunciation: a non-native speaker produces some sounds differently, and the model
fails on those words.

**Our claim is that this explanation is incomplete.** Words that a non-native speaker pronounced
*correctly*, as judged by trained phoneticians, are still misrecognized about three times as often as
native readings of the same words. We call the difference the **accent penalty**. We then show where
the penalty comes from. Most of it travels with the word's own audio, a smaller part comes from the
accented context, and it is already present before Whisper's decoder.

The paper draft is in `../paper/` at the repository root (`paper/sections/*.tex`). The numbers
behind it are in `paper/analysis/numbers.md`. The original research plan is in
`specs/Proposal B Execution Plan Group Invariance of Internal Error Signals in ASR.md`. That plan
predates the current focus; the accent penalty (Stage 8 onward) is now the main line.

## 2. What the data must provide, and why

The main measurement (Stage 8) compares error rates of three classes of words:

- **N**: words read by native speakers;
- **C**: words read by non-native speakers and judged *correctly pronounced*;
- **D**: words read by non-native speakers and judged *mispronounced* (deviant).

The accent penalty is the error rate of C minus the error rate of N. For this to mean what we claim,
the data must meet four requirements.

**Requirement 1: natives and non-natives read the same text.** We compare words only at the same
*position*. A position is a sentence plus a word index in that sentence (in code: the `key` column,
`sentence_id#ref_idx`). At a position, the word, its neighbours, its frequency and its place in the
sentence are identical for both groups. So a difference in error rate cannot come from harder or
rarer words. It can only come from the speaker. Speakers do not all have to read every sentence.
A position is used only if at least one native **and** at least one non-native read it. Words at
positions read by only one group are dropped (`matched_positions` in
`scripts/stage_8_accent_penalty.py`). The difference is computed within each position and then
averaged over positions (`matched_diff`).

**Requirement 2: a per-word pronunciation judgment for every non-native word.** This is what lets us
split non-native words into C and D. Native words do **not** need this judgment. They are the
reference: by definition, they show how the word is normally pronounced. (In the Speech Accent
Archive, the transcribed natives' pronunciations *define* what counts as correct; see section 4.3.)

**Requirement 3: comparable recording conditions, or a control.** If natives were recorded with better
equipment, the gap could be a recording artefact. For ARCTIC this is handled by Stage 9, which makes
the native audio sound like the non-native audio and shows that 95–99% of the penalty remains. In
the Speech Accent Archive, both groups were recorded by the same project, and Stage 8 also reports
the penalty within thirds of recording quality.

**Requirement 4: enough speakers per group.** Uncertainty comes mostly from speakers. All intervals
come from a two-level bootstrap that resamples speakers and then their utterances (`boot` in
`stage_8_accent_penalty.py`). With few natives, intervals are wide and a reviewer can say the result
rests on a handful of voices.

### Two kinds of "transcript". This distinction matters.

- **The text that was read** (orthographic: which words). Needed for **every** recording, native or
  not, because the model's output is scored against it. In ARCTIC it comes with each recording. In the
  Speech Accent Archive everyone reads the same paragraph, so it is known for every recording.
- **A phonetic transcription or annotation** (which sounds the speaker produced). Needed only to
  label **non-native** words as C or D. In L2-ARCTIC it is the annotators' phone-level TextGrid
  annotation. In the Speech Accent Archive it is the narrow IPA transcription.

So a native recording works without a phonetic transcription. There is one catch. A phonetic
transcription also reveals when a speaker skipped, repeated or misread a word. Without it, a skipped
word would count as a model error. For natives this can only *raise* the native error rate, which
*shrinks* the penalty. That is why natives without a phonetic transcription are used only in a
robustness check, never in the main result (section 4.3).

### Where the matched design is *not* used

Stages 3–7 (the earlier error-detection analyses: probes, transfer, patching, confidence) compare
whole groups, not matched positions. They are not part of the accent-penalty claim. Stage 12
(cross-splicing) always pastes a word into another speaker's recording of the *same* sentence.

## 3. The datasets in one paragraph each

- **L2-ARCTIC v5.0**: 24 non-native speakers of English. There are four for each of Arabic, Mandarin,
  Hindi, Korean, Spanish and Vietnamese. Each read about 1,130 ARCTIC prompts. For 150 utterances per
  speaker (3,599 in total), annotators marked every phone that was substituted, deleted or inserted.
  This is the non-native side of the main results. Licence CC BY-NC 4.0.
- **CMU ARCTIC**: the same ARCTIC prompts read by native speakers. We use four US speakers (bdl, clb,
  rms, slt), who read all 1,132 prompts. This is the native side of the main results. The Hugging Face
  copy `MikhailT/cmu-arctic` has 18 speakers. The other 14 are being added as extra natives after a
  listening check (section 4.2), because their nativeness is not documented.
- **Speech Accent Archive (SAA)**, George Mason University: 3,019 recordings of people reading one
  69-word paragraph ("Please call Stella..."). 1,266 have a narrow IPA transcription. Of the 1,243
  speakers that have both audio and a transcription, 185 are native English speakers. There are also
  about 470 native English recordings without a transcription. 430 of all 658 native English speakers
  were born in the US. This is the replication dataset. Licence CC BY-NC-SA 4.0; cite Weinberger
  (2015). Data comes from OSF: project `yh23d` (transcriptions, mp3, speaker sheet) and `e2j5y` (FLAC).

## 4. State of each dataset (as of 2026-12-23)

All data lives on CHPC scratch under `$AES_RAW` (default `/scratch/general/vast/$USER/aes/data/raw`).
Paths are set in `chpc/settings.sh` and `slurm/env.sh`. Note that they contain `$USER`: if you
prepare data under your own account, the owner's runs will not see it. See section 7.

### 4.1 L2-ARCTIC and the four CMU natives: **done, in use**

These are in place on the owner's scratch, and all current results use them (Stages 8–12). No work
is needed. For reference, see `build_l2arctic` and `build_cmu_arctic` in `src/aes/data/builders.py`.
Annotations are read by `deviant_flags` in `stage_8_accent_penalty.py`.

### 4.2 Extra CMU ARCTIC speakers: **downloaded; nativeness labels missing**

- All 18 speakers are converted on CHPC (`scripts/convert_hf_cmu_arctic.py --all`).
- Three clips per extra speaker are made by `scripts/cmu_listening.py`. It also writes the template
  `$AES_RAW/cmu_arctic/speaker_labels.csv` (columns `speaker,native,accent,note`).
- **Missing**: the `native` column (yes / no / unsure) for the 14 speakers aew, ahw, aup, awb, axb,
  eey, fem, gka, jmk, ksp, ljm, lnh, rxr and slp. Known from the Lhotse recipe: awb is Scottish, jmk
  Canadian and ksp Indian.
- Only speakers marked `yes` join as natives, through corpus `cmu_arctic_ext` (`cmu_ext_speakers` and
  `build_cmu_arctic_ext` in `builders.py`).
- Seven of the 14 read only the first ~593 prompts (the "a" set), so they cover about half of the
  positions. That is fine because of Requirement 1.
- A local copy of the clips and template exists on the owner's laptop
  (`~/Downloads/manual_checking/cmu_listening` and `.../cmu_arctic/speaker_labels.csv`).

### 4.3 Speech Accent Archive: **partly downloaded; preparation not yet run**

- **Download.** On CHPC, a first run fetched about 1,730 of 2,509 files before OSF's rate limit
  stopped it. A local download on the owner's laptop (`~/Downloads/manual_checking/saa`) has all
  1,266 transcriptions, the speaker sheet, and most audio files. It is still running and also fetches
  the ~470 untranscribed native recordings. `scripts/saa_download.py` fetches whatever is missing and
  skips files already present.
- **Preparation** (`scripts/saa_prepare.py`, not yet run on CHPC):
  - `--step align` (GPU, about 30 minutes): a wav2vec2 CTC forced aligner finds word times. Each
    reading is cut into its 4 sentences, midway between words. Readings that are off-script
    (wav2vec2 greedy WER > 0.8), longer than 150 s, unalignable, or that give a sentence outside
    0.5–29.5 s are dropped. It writes `$AES_RAW/saa/aes_manifest_input.csv` and
    `outputs/saa/alignment`.
  - `--step labels` (CPU, a minute): aligns each IPA transcription to the paragraph words
    (`src/aes/data/saa.py`, `align_to_paragraph`). Each word gets a kind: match, split, merged,
    unread or far. A non-native word is **canonical (C)** if its broad phonemic form equals a form
    used by at least 2 transcribed natives, and **deviant (D)** otherwise (`label_words`). Only match
    and split words get a label. It writes `outputs/word_labels/saa.parquet`.
- **The rule for natives in Stage 8** (commit `0c8f59c`):
  - A word of a transcribed speaker counts only if it lined up with the paragraph. This holds for
    natives as well as non-natives, so a word a native skipped is not scored as a model error.
  - Natives without a transcription are aligned and decoded, but kept out of the main analysis.
  - Stage 8 reports `p1_by_native_set.csv` with three rows, fixed in advance: (1) main, transcribed
    natives only; (2) plus untranscribed natives; (3) US-born transcribed natives only.
- **Checks already run.** On the files downloaded so far (about 570 speakers), the labels step
  passed. 87% of words matched or split, against a threshold of 85%. Deviant shares by first
  language were sensible: Finnish 7%, Dutch 9%, German 11%, Arabic 21%, Amharic 28%.
- Birthplace comes from `speaker_information.xlsx`, keyed on its `speech_sample` column, and is stored
  as `dialect_region` in the manifest. Do not key on `speakerid`, which is a running number.

## 5. Code map: read these before working

Read in this order. Each file has a docstring that explains its design.

1. `chpc/README.md`: how runs work on CHPC (settings, ledger, reruns, bundles).
2. `chpc/settings.sh`, `slurm/env.sh`: paths, the Hugging Face cache on scratch, environment.
3. `src/aes/data/builders.py`, `src/aes/data/manifest.py`: how each corpus becomes a manifest (one row
   per utterance: utt_id, speaker, audio path, text, split, native, first language, ...). Corpora
   without a native builder use the generic builder, which reads `aes_manifest_input.csv`.
4. `src/aes/align/normalize.py`, `src/aes/align/rules/*.py`: text normalization per corpus.
5. `scripts/stage_8_accent_penalty.py`: `classified_words`, `matched_positions`, `matched_diff`,
   `boot`. This is what the data feeds, and it defines what "valid data" means.
6. `src/aes/data/saa.py`, `scripts/saa_prepare.py`, `scripts/saa_download.py`: the archive pipeline.
7. `scripts/convert_hf_cmu_arctic.py`, `scripts/cmu_listening.py`: extra CMU speakers.
8. `chpc/8_get_new_data.sh` (login node: downloads) and `chpc/9_new_experiments.sh` (GPU: everything
   after data). The `data` part of step 9 runs the archive preparation and builds the manifests.
9. `tests/test_acl_batch.py`: the tests for all of the above, including an end-to-end archive fixture.

Run the tests locally with `PYTHONPATH=src python -m pytest -q tests` (all 52 pass at commit
`0c8f59c`).

## 6. Tasks for the collaborator

Do them in this order. Each has a check that must pass before moving on.

### Task A: finish the Speech Accent Archive download

- **Option 1, from the owner's laptop copy** (recommended; most files are already there):
  `rsync -av --ignore-existing <laptop>/manual_checking/saa/ <chpc>:$AES_RAW/saa/`
- **Option 2, on a CHPC login node** (compute nodes have no internet):
  ```bash
  source chpc/settings.sh && aes_activate
  python scripts/saa_download.py --out $AES_RAW/saa --gap 2
  ```
  Rerun it until it reports `0 failed`.
- **Check:** `$AES_RAW/saa/txt` has 1,266 files. `$AES_RAW/saa/flac` has about 1,243 transcribed
  speakers plus about 470 `english*` files without a transcription. The last line should say
  "0 transcribed speakers have no FLAC file", or a handful that OSF truly lacks. List any missing
  names in your report.
- Pitfalls we hit:
  - OSF rate-limits fast clients with HTTP 429; the script spaces requests and pauses.
  - OSF's paged API (`api.osf.io`) was down for hours, so the script lists folders through the file
    server (`files.osf.io`) instead.
  - On macOS, Python's urllib stalled on OSF's file server while `curl` worked. If downloads crawl on
    a Mac, use curl.

### Task B: label the 14 extra CMU speakers by ear

- Listen to the three clips per speaker. Fill `native` with yes, no or unsure in
  `$AES_RAW/cmu_arctic/speaker_labels.csv`. Use `accent` for what you hear (e.g. "General American",
  "Indian English") and `note` for anything odd.
- **Criterion:** mark `yes` only if the speaker sounds like a native speaker of North American (US or
  Canadian) English, and write which one in `accent`. The four existing natives are US speakers. Mark
  other accents, native or not (for example Scottish or Indian English), as `no`, with the accent
  written in `accent`. Ideally, two people label independently; record disagreements in `note`.
- **Check:** every row has a value. Send the file to the owner before Task D.

### Task C: spot-check the archive labels by ear (quality control, about 1–2 hours)

The C/D labels come from an automatic alignment of IPA text to the paragraph. Before the GPU run,
check that they are trustworthy.

1. Run the labels step on CPU (it needs only `txt` and `flac`):
   `python scripts/saa_prepare.py --config configs/saa/saa_whisper_large_v3.yaml --step labels`
2. From `outputs/word_labels/saa.parquet`, draw 40 random non-native words labelled C and 40 labelled
   D (fixed seed; save the list). For each, read the speaker's IPA transcription. If you can, also
   listen to the word, using the times from the align step (Task D) or by ear in the full reading.
   Record whether the label looks right.
3. **Check:** report the share of C words that are really canonical and of D words that are really
   deviant. If either is below about 85%, stop and report. The alignment or the native-form
   threshold (`--min-native`, default 2) may need changing. Do **not** change thresholds yourself
   after looking at error rates, because that would bias the analysis (section 8).

### Task D: run the archive preparation on a GPU node

```bash
bash chpc/0_request_gpu_node.sh
PARTS="data" bash chpc/9_new_experiments.sh
```

This runs `saa_prepare.py --step align`, then `--step labels`, then Stage 0 manifests for `saa` and
for the natives (`cmu_arctic_ext`, which needs Task B's labels).

**Checks** (read the reports under `$AES_OUTPUTS/reports/`):
- `stage_saa_align/.../report.md`: "most readings kept" passes (at least 80% of readings). Note how
  many readings were dropped for each reason.
- `stage_saa_labels/.../report.md`: "most words line up" passes (at least 85% matched or split).
- `stage_0/...`: the `saa` manifest has about 4 × (kept readings) utterances. The `native` flag is
  true for `english*` speakers only. `has_phone_annotation` is false exactly for the untranscribed
  natives. `dialect_region` is filled for most speakers.
- Listen to 10 random cut sentences (`start_s` and `end_s` in the manifest). Each should start and end
  in a pause, with no word cut off.

### Task E: report back

Send the owner a short note with the counts from each check, the missing-file list, the C/D spot-check
results, the filled `speaker_labels.csv`, and anything that surprised you. Then the owner runs the
experiments (`PARTS="natives saa stage13 vibevoice" bash chpc/9_new_experiments.sh`).

## 7. Working on the owner's data on CHPC

- Paths default to `/scratch/general/vast/$USER/...`. If you work under your own CHPC account, agree
  with the owner on one of two options:
  - (a) Prepare everything in your scratch, then copy it into the owner's `$AES_RAW` with permissions
    that let them read it.
  - (b) Both of you set `AES_SCRATCH` to a shared group directory before sourcing `chpc/settings.sh`.

  Do not write into the owner's scratch without agreeing first.
- **Model downloads always go to scratch, never to `$HOME`**: `HF_HOME=/scratch/general/vast/$USER/huggingface`,
  `HF_HUB_CACHE=$HF_HOME/hub`. `slurm/env.sh` sets this unconditionally; keep it that way.
- Scratch deletes files that nobody opens for 60 days. Every download script can simply be rerun.
- Never commit data, audio, manifests or outputs to git. Commit code changes on a new branch off
  `chpc_pilot_1`, with tests, and let the owner merge them.

## 8. Rules that keep the method clean

- **Do not tune anything on error rates.** Thresholds that define the data (C/D rule, `--min-native`,
  `--max-cost`, reading-drop rules, which natives are "main") are fixed *before* any model results are
  seen. If a check fails, report it; do not adjust a threshold until the penalty looks better.
- **The main analysis rows are fixed in advance.** For the archive, the main comparison uses
  transcribed natives only. Untranscribed and US-born natives are robustness checks.
- **The same word rule for both groups.** Any filter applied to words (for example, "lined up with the
  text") must apply to natives and non-natives alike.
- **Speaker-level splits are deterministic** (`hash_unit` with a fixed seed): development speakers
  for exploring, confirmation speakers held back. Do not reassign speakers.

## 9. Open questions for the owner

- Should native non-US accents (Scottish, Canadian, British in the archive) count as natives? The
  current plan is US English as the main native group for CMU, and all transcribed natives as the main
  group for the archive, with US-born only as a robustness check.
- Should the archive non-natives be limited to speakers who learned English after childhood (the
  speaker sheet has `onset_age`)? This is not planned so far; it could be a robustness check.
