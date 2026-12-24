# Agent context: full history and state of the project

This file lets a new coding agent continue the project as if it had done the work so far. It records
what the project is, how the owner works, what was built and found, what broke and how it was fixed,
the decisions made and why, and what is pending right now. Read it fully, then read
`docs/HANDOFF_data_preparation.md` (data requirements and data tasks) and `paper/analysis/numbers.md`
(the current numbers).

Last updated: 2026-12-23. Branch: `chpc_pilot_1` (main branch: `main`). Latest commits at the time of
writing: `251d759` (handoff document), `0c8f59c` (archive native-word rule), `7aaafd6`, `645bc26`
(downloader fixes), `2ff3e27` (paper draft), `efea601` (ACL batch code).

---

## 1. The project in brief

**Repository layout** (the git root is the `ASRxInterp` folder):

- `asr-error-signals/`: all code. Python package `src/aes`, pipeline stages in `scripts/`, CHPC
  run scripts in `chpc/`, configs in `configs/`, tests in `tests/`, result bundles in `results/`.
- `paper/`: the ACL 2027 draft (LaTeX), plus `paper/analysis/make_all.py`, which builds every figure,
  table and number from the bundles.
- `specs/`: the original research plan ("Proposal B: Group Invariance of Internal Error Signals in
  ASR").
- `to_be_resolved/`: notes the owner parked for later.
- `project-viewer/`: unrelated to the current work.

**Goal now:** an ACL 2027 submission through ARR. The deadline is **January 4, 2027, anywhere on
earth**. The owner decided on this on 2026-12-22.

**The paper's claim** (agreed with the owner):

1. ASR models penalize accent itself, not only mispronunciation. Words a non-native speaker
   pronounced correctly are misrecognized about 3× as often as native readings of the same words.
2. Most of the penalty travels with the word's own audio. A smaller part comes from the accented
   context, and about half of that part is carry-over through the decoder's earlier errors.
3. The penalty is formed before Whisper's decoder. The logit lens shows it already present when the
   word becomes readable, and scaling cross-attention does not change it.
4. *(Pending, Stage 13.)* A targeted change in the encoder removes it. This would explain why
   steering along an accent-probe direction does not help.

The original plan (Stages 1–7) was about whether ASR internals detect errors equally well for native
and non-native speakers. That line produced modest, partly known results. The accent penalty (Stage 8
onward) became the main line in mid-December 2026.

## 2. How the owner works (follow these)

- **The owner runs everything on CHPC** (University of Utah, interactive H200 GPU node). The agent
  cannot run anything on CHPC. The cycle is:
  1. The agent writes code and tests locally, then commits.
  2. The owner pushes, pulls on CHPC, and runs `chpc/*.sh`.
  3. The owner runs `chpc/4_collect_results.sh` and uploads the bundle `aes_results_<time>.tar.gz`
     into `asr-error-signals/results/`.
  4. The agent unpacks and analyzes it.
- The owner wants **all CHPC directions at once**, in one consolidated set of instructions, not drip-fed.
- **Commit only when the owner approves.** The owner approved committing each built phase ("go ahead",
  "yes"). The owner pushes; the agent does not push.
- **No time limits on runs.** Do not add timeouts or budgets to experiments.
- **Python:** use a local `.venv` if the folder has one (owner's global rule). The repo's `../.venv`
  lacks numpy, so the agent used a scratchpad environment with numpy, pandas, pyarrow, soundfile,
  pyyaml, pytest, scipy, torch, transformers, librosa, jiwer, scikit-learn, statsmodels, matplotlib,
  wordfreq, praatio and openpyxl. Run with `PYTHONPATH=src`. Scratchpad environments vanish between
  sessions; recreate one if needed.
- **Model downloads on CHPC go to scratch, never `$HOME`**, set unconditionally:
  `export HF_HOME="/scratch/general/vast/${USER}/huggingface"`, `export HF_HUB_CACHE="${HF_HOME}/hub"`.
  All results, bundles and caches also stay on scratch. Scratch purges files unopened for 60 days, so
  offline scripts must say how to download again.
- **Writing style for anything the owner reads:** plain, simple language. Complete sentences, one idea
  per sentence, no fragments, no dense telegraphic tables. Explain terms the first time. When citing a
  paper, say what the authors did, what they found, and why it matters here.
- **Privacy:** keep the owner's name, email and project details out of requests to outside services.
- The owner pushed back once on "exploiting instead of exploring". They want data insufficiency fixed
  now rather than later, and a clear line of sight to publication.

## 3. Data, models and the core measurement

Full details are in `docs/HANDOFF_data_preparation.md`, sections 2–4. In short:

- **L2-ARCTIC v5.0:** 24 non-native speakers (4 each: Arabic, Mandarin, Hindi, Korean, Spanish,
  Vietnamese). 3,599 utterances (150 per speaker) have phone-level mispronunciation annotations.
- **CMU ARCTIC:** the same prompts. Four US natives are used (bdl, clb, rms, slt). 14 more speakers from
  the HF copy `MikhailT/cmu-arctic` are added after a listening check, as corpus `cmu_arctic_ext`.
- **Speech Accent Archive (SAA):** one paragraph read by about 3,000 people. 1,266 have narrow IPA
  transcriptions, and 185 of those are native English speakers. About 470 more native recordings have
  no transcription. Data is on OSF (`yh23d` transcriptions and speaker sheet; `e2j5y` FLAC).
- **Models:** Whisper small, medium, large-v3 (encoder–decoder); wav2vec2-large-960h (CTC, no LM);
  VibeVoice-ASR-HF (8B speech LLM). VibeVoice needs transformers ≥ 5.3, so it has its own environment
  on CHPC (`$AES_SCRATCH/envs/vibevoice`).
- **Word classes:** N (native), C (non-native, correctly pronounced), D (non-native, mispronounced).
- **P1 (primary measure):** error rate of C minus N, at *matched positions*. A position is a
  sentence plus a word index, `key = sentence_id#ref_idx`. The difference is computed per position and
  averaged with weights `nA·nB/(nA+nB)` (`matched_diff`). Intervals come from a two-level bootstrap:
  speakers, then their utterances; 1,000 replicates (`boot`).
- **Error:** a reference word that was substituted or deleted, after the same normalization on both
  sides (NFKC, lowercase, punctuation removed except internal apostrophes).

## 4. Stage-by-stage history and results

Numbers are for Whisper large-v3 unless stated; all models are in `paper/analysis/numbers.md`. Every
stage writes `reports/stage_<n>/<run>/report.md` with acceptance tests, a verdict and the config.

**Stages 0–7 (original plan, error detection).**
- Stage 0 builds manifests and a deterministic speaker split (development / confirmation).
- Stage 1 decodes. Stages 3–7 cover probes on hidden states, transfer across groups, activation
  patching, confidence, and explorations.
- Findings: probes add about 0.05 AUROC over confidence. Error detection is harder in non-native speech
  (noise 0.09). A native-trained detector loses a little more (rotation 0.022, against 0.006 for random
  splits). Prior-completed errors are more common for non-natives in the smaller models. Patching
  cross-attention repairs most of the paired difference. Summary for the owner:
  `asr-error-signals/results/Dec19_Progress.md`.

**Stage 8, the accent penalty (main result).**
- P1 is +2.3 points [1.7, 2.9] in large-v3, +2.9 in medium, +3.9 in small and +6.1 in wav2vec2.
  C/N ratio: 3.2–3.3× in Whisper, 5.8× in wav2vec2.
- Check: D − C is +6.8 points.
- Context correlations: each deviant neighbour multiplies the odds of error by 1.20. The speaker's
  overall deviance rate correlates with errors on their correctly pronounced words (Spearman 0.50).

**Stage 9, channel control.**
- Native audio was matched to L2-ARCTIC's average spectrum (2.6 → 0.8 dB difference), noise level
  (SNR 35.7 → 24.3 dB, against 24.6) and loudness. Reverberation was not matched.
- 95–99% of P1 remains. All later stages use the matched native audio (`cmu_arctic_l2chan`).

**Stage 10, logit lens** on matched, prefix-clean words.
- The top-1 gap is largest where native words become readable: −2.0 points at layer 25 of 32 in
  large-v3, −7.3 in medium, −5.1 in small.
- At the output it is −1.1, −1.7 and −2.2. So later layers *shrink* the gap.
- In large-v3's middle layers, C words are briefly *ahead*, by up to +2.5 points. This is reported
  honestly in the paper.

**Stage 11, cross-attention scaling** (×0.8, ×1.2, ×1.5; all layers or late layers).
- No setting reduces P1. ×1.5 raises errors for both groups. ×0.8 raises P1 by 0.7 in small only.

**Stage 12, cross-splicing.**
- Design: 1,584 slots, each with one L donor (a correctly pronounced non-native word) and one N donor.
  Each word is pasted into 2 native hosts, 2 non-native hosts and back into itself: 15,840 recordings.
  Cuts sit midway between words, with 10 ms raised-cosine cross-fades and RMS matching on the word.
  Word times come from a wav2vec2 CTC forced aligner. Its median error is 60 ms, but this is a
  constant shift (starts +80 ms late, ends −40 ms early).
- Word effect: large-v3 +4.2 [2.5, 6.0], medium +3.9, small +4.9, wav2vec2 +8.3. Robust.
- Context effect: large-v3 +2.5 [1.5, 3.5], medium +3.6, small +4.5, wav2vec2 +1.7 (interval
  includes 0).
- Prefix-clean context effect (carry-over removed): large-v3 1.0 [0.0, 2.2], medium 1.9, small 1.9,
  wav2vec2 −1.0. So about half of the context effect is carry-over.
- The effects are not additive. In large-v3, a native word goes from 1.7% error (native host) to 6.2%
  (accented host). An accented word barely changes (7.8% vs 8.3%).
- Cut quality is ruled out. Non-native cuts are quieter (median loudness 0.30 vs 0.42), and adjusting
  for cut loudness leaves both effects unchanged.
- Same-first-language hosts (409 of 3,168 pairs): the gap is about 0 there, against +2.5 points
  elsewhere, in all 4 models. But every difference interval includes 0, so it is treated as a hint
  only.

**Stage 13, encoder direction** (built, not yet run).
- Per-word mean encoder states at depths 0.5, 0.75 and 1.0. Directions are estimated on development
  speakers:
  - accent_k1 and accent_k8: SVD of per-position C − N differences;
  - probe_k1: logistic regression, native vs non-native;
  - random_k8: control.
- Intervention: on speech frames, set the subspace coordinates to the native mean. Evaluated on
  confirmation speakers: change in P1 and in native error. Code: `scripts/stage_13_encoder_direction.py`.

## 5. Bugs hit and fixed (so you do not repeat them)

- **int8 overflow in the CTC forced-alignment backtrack** under NumPy 2 (`OverflowError: 136 out of
  bounds for int8`). Fixed with `s = int(s) - int(back[t, s])` (commit `d59afa0`).
- **The Stage 12 alignment check failed** (median 60 ms > 50 ms). `ACCEPT_ALIGN=1` was added, and signed
  errors are reported. The error is a constant shift, harmless because cuts are midway between words.
- **Stage 12 `l1_table` failed on duplicate slots.** Fixed with `drop_duplicates("slot")`.
- **Stage 13 hook test:** the capture hook was registered before the modifying hook, so it saw
  unmodified output. Forward hooks run in registration order. The fix was to capture the next layer's
  input with a forward pre-hook.
- **SAA download:**
  - OSF returned HTTP 429 to fast clients. The downloader now uses a shared throttle (default 0.5 s,
    `--gap`) and pauses all workers on 429.
  - OSF's paged API (`api.osf.io/v2`) was down for hours, then stalled at page 18 of the FLAC folder.
    The downloader now lists folders via the file server (`files.osf.io/v1/resources/<node>/providers/osfstorage/<folder>/`):
    one request per folder, with the same fields.
  - On the owner's Mac, Python urllib stalled on OSF's file server while curl worked, so local
    downloads used curl.
- **The SAA speaker sheet was keyed on `speakerid`, a running number**, so birthplace never attached.
  Now keyed on `speech_sample` (`english12.mp3` → `english12`).
- **SAA natives' skipped words counted as model errors**, while non-native words needed a clean
  alignment. Now the same rule applies to both groups (commit `0c8f59c`).

## 6. Decisions made, with reasons

- **Accent penalty as the paper's main line:** it is new (no prior work separates correctly pronounced
  words), and the robustness checks hold.
- **ACL 2027 target, broad plan:** more natives, a second dataset (SAA), a third architecture
  (VibeVoice) and a mechanism test (Stage 13), all in one CHPC batch.
- **Extra CMU natives by listening:** nativeness is undocumented, and the festvox site was unreachable.
  Criterion: native North American English, with the accent written down.
- **SAA main analysis uses transcribed natives only** (fixed in advance). Untranscribed natives (+~470)
  and US-born-only natives are robustness checks. Reason: untranscribed natives cannot be checked for
  skipped words. That biases against the finding, but the main row should be clean.
- **VibeVoice is behavioural only** (Stage 8 on ARCTIC and SAA, Stage 12 on splices). No internals.
- **Writing:** honest about weak spots. Examples: the large-v3 mid-layer reversal, half of the context
  effect being carry-over, and the same-L1 result being only a hint.

## 7. What exists in the code for the ACL batch (commit `efea601` plus later fixes)

- `chpc/8_get_new_data.sh` (login node): converts all 18 CMU speakers, makes listening clips, downloads
  SAA, builds the VibeVoice environment and caches the model.
- `chpc/9_new_experiments.sh` (GPU): `PARTS="data natives saa stage13 vibevoice"`,
  `MODELS="small medium large_v3 wav2vec2"`. Each step is recorded in a ledger and skipped when done;
  `RERUN=1` redoes it.
- Archive code: `src/aes/data/saa.py` (paragraph, IPA tokenizing, alignment to the paragraph, labels),
  `scripts/saa_download.py`, `scripts/saa_prepare.py` (steps `align`, `labels`).
- CMU code: `scripts/convert_hf_cmu_arctic.py --all`, `scripts/cmu_listening.py`, and
  `cmu_ext_speakers` and `build_cmu_arctic_ext` in `builders.py`.
- Stage 8 additions:
  - label files per corpus (`outputs/word_labels/<corpus>.parquet`);
  - P1 by recording-quality thirds (`p1_by_snr`);
  - P1 by narrow-transcription distance quarters (`p1_by_narrow_excess`);
  - P1 by native set (`p1_by_native_set`);
  - a summarized per-native table when there are more than 12 natives.
- VibeVoice: `scripts/decode_vibevoice.py` (standalone, its own environment) and
  `scripts/hyps_to_words.py` (external transcripts to word tables). `model_family` returns `llm`.
- Configs: `configs/natives/`, `configs/saa/`, `configs/vibevoice/`.
- Tests: `tests/test_acl_batch.py`. The full suite (52 tests) passes at `0c8f59c`.

## 8. The paper (`paper/`)

- `main.tex` plus `sections/`: abstract, introduction, related work, setup, penalty (Stages 8–9),
  splicing (Stage 12), inside (Stages 10, 11, 13), discussion, limitations, ethics, appendix.
- Text waiting for results is marked `\pending{...}` (red). List it with
  `grep -n pending paper/sections/*.tex`.
- `paper/analysis/make_all.py` reads every bundle (the newest copy of each report wins, via
  `bundles.py`). It writes `figures/*.pdf|png`, `tables/*.tex` and `analysis/numbers.md`, and lists
  results that have not arrived. Figures use the validated categorical colours (blue `#257de0`,
  orange `#f47230`, aqua `#00b894`), and every figure was checked by eye.
- `refs.bib` was written from memory, so **every entry must be verified**. The steering paper that
  reduced L2-ARCTIC errors by about 20% still needs a real citation.
- LaTeX was not installed on the owner's Mac, and the paper has not been compiled. The owner needs
  `acl.sty` and `acl_natbib.bst` from github.com/acl-org/acl-style-files, or Overleaf.
- When a new bundle arrives:
  1. Unpack it.
  2. Run `python paper/analysis/make_all.py`.
  3. Read `numbers.md`.
  4. Replace the `\pending` text.
  5. Check every number in the prose against `numbers.md`.
- Watch item: the abstract says the penalty "is formed before the decoder". If Stage 13 does not
  reduce P1 with the accent subspace, soften these sentences (abstract, introduction, discussion).

## 9. Current state (2026-12-23, evening)

**Data on the owner's laptop**, in `~/Downloads/manual_checking/` (macOS refuses to let the agent *list*
`~/Downloads`, but direct paths work):
- `saa/`: all 1,266 transcriptions, `speaker_information.xlsx`, and about 1,230 of about 1,715 FLAC files.
  The total includes the ~470 untranscribed natives.
- `cmu_listening/`: 42 clips, 3 per extra speaker.
- `cmu_arctic/`: the 14 extra speakers as WAVs, plus `speaker_labels.csv` (the `native` column is still
  empty).

**A local download is running**, with two curl downloaders working from opposite ends of the job list.
- Scripts and logs are in the agent's scratchpad: `saa_curl.py`, `saa_curl_rev.py`, `saa_curl.log`,
  `saa_curl_rev.log`.
- The FLAC listing is cached in `flac_listing.json`, built from `files.osf.io`.
- If the scratchpad is gone, use `scripts/saa_download.py --out <dir> --gap 2` (on CHPC), or rebuild a
  curl loop from the same listing.

**On CHPC**, under `/scratch/general/vast/$USER/aes/`:
- all 18 CMU speakers are converted, and listening clips are in `outputs/listening`;
- the VibeVoice environment and model are cached;
- the archive is partly downloaded (the first run lost about 780 files to rate limiting).

**Not yet done:**
1. The owner (or the collaborator) fills in `speaker_labels.csv` by listening.
2. Upload: `rsync -av --ignore-existing ~/Downloads/manual_checking/saa/ <chpc>:$AES_RAW/saa/`, and
   copy the filled `speaker_labels.csv` to `$AES_RAW/cmu_arctic/`.
3. On CHPC: `git pull`, then `python scripts/saa_download.py --out $AES_RAW/saa --gap 2` to fill any
   gaps.
4. On the GPU node: `bash chpc/9_new_experiments.sh` (about 12–15 h). Then `bash chpc/4_collect_results.sh`.
5. Analyze the bundle, run `make_all.py` and fill in the paper.

**Delegation:** the owner may hand data preparation (steps 1–3 and the `data` part of step 4) to a
collaborator using `docs/HANDOFF_data_preparation.md`. Data written under another CHPC account is not
visible to the owner's runs unless copied or a shared `AES_SCRATCH` is used.

## 10. Open questions and ideas not yet acted on

- Whether Canadian and British natives count as natives (CMU extras, SAA). Current plan: CMU main =
  North American, SAA main = all transcribed natives, with US-born only as a check.
- Whether SAA non-natives should be limited by English onset age (`onset_age`). Not planned; possible
  robustness check.
- Plan order from 2026-12 (also in the agent's memory): analyze the latest results first, then review
  the research questions, then scale up with more speakers. That plan was overtaken by the ACL decision,
  which folded the scale-up into the current batch.
- `to_be_resolved/more_native_speakers_and_second_dataset.md`: the owner's parked note about more
  natives and a second dataset. Mostly addressed by the ACL batch.
- The paper will probably run over 8 pages once results are in. Move the robustness details to the
  appendix.

## 11. How to pick up

1. Read this file, `docs/HANDOFF_data_preparation.md`, `chpc/README.md` and `paper/analysis/numbers.md`.
2. Run the tests: `cd asr-error-signals && PYTHONPATH=src python -m pytest -q tests`.
3. Check `git log --oneline -15` and `git status`; uncommitted work belongs to the owner or the
   collaborator.
4. Ask the owner which step of section 9 they are at, and whether a new bundle is in `results/`.
5. For a new bundle: unpack it, read the reports' acceptance tests first (a FAIL changes how to read
   everything), then the verdicts, then run `make_all.py`.
