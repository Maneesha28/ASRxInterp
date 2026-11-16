# Proposal B Execution Plan: Group Invariance of Internal Error Signals in ASR

Nov 15, 2026 · @Maneesha Rani Saha

## Goal and scope

Build a reproducible pipeline that tests whether an ASR model's internal "this word is wrong" signal works equally well for every speaker group, and that locates where group-specific errors enter the decoder.

Everything runs on frozen, pretrained models and existing corpora. No ASR model is fine-tuned and no data is collected or annotated.

|  | Question | Stage | Main output |
| --- | --- | --- | --- |
| RQ1 | Can word-level correctness be read from hidden states, and does that beat output confidence? | 3 | AUROC per model, layer and group, against baselines |
| RQ2 | Does a probe trained on one group transfer to another, and if not, why? | 4 | Transfer matrix; split of the gap into shift, rotation and noise |
| RQ3 | For the same sentence, which decoder components separate a correct token for one speaker from a wrong token for another? | 5 | Restoration map by layer and component; error-regime mix by group |
| RQ4 | Can the internal signal give a fairer confidence estimate? | 6 | Worst-group AUROC, calibration gap, error-catch parity |

**Models**

| Model | Checkpoint | Used in stages |
| --- | --- | --- |
| Whisper small, medium, large-v3 | `openai/whisper-small`, `openai/whisper-medium`, `openai/whisper-large-v3` | 1 to 6 |
| wav2vec2 (CTC) | `facebook/wav2vec2-large-960h` | 1 to 4 |
| Qwen2-Audio (optional stretch) | `Qwen/Qwen2-Audio-7B` | 1 to 4 |

**Out of scope:** fine-tuning, new data, synthetic speech, frame-level encoder patching, non-English speech, and the workflow simulations of Proposal A.

Build and validate the whole pipeline on the pilot configuration first: Whisper small on L2-ARCTIC and CMU ARCTIC. Scale to other models and corpora only after the pilot gates pass.

## Ground rules for the agent

The scientific claims depend on these rules; a result produced by breaking one is unusable.

1. **Models stay frozen.** Never fine-tune or modify ASR weights. Only probes, calibrators and forward hooks are trained or added.
2. **External corpora are evaluation only.** Never fit, tune or calibrate anything on Fair-Speech, CORAAL or EdAcc. Fair-Speech's agreement also forbids any model that predicts its demographic labels.
3. **Select on development, report on confirmation.** Choose every layer, threshold and hyperparameter on development speakers. Touch confirmation speakers once, for final numbers.
4. **Split by speaker.** No speaker appears in two splits. Assert this in code.
5. **Group labels never enter a model's inputs.** They are used only for sampling, loss weighting and evaluation.
6. **Pass acceptance tests before moving on.** If a test fails or a gate is not met, stop and write a short report. Do not tune until it passes.
7. **Report what was measured.** Include nulls and failures. Never fill a missing result with an estimate. Log config, git commit, seed and library versions for every run.
8. **Benchmark before large jobs.** Time 500 utterances, print projected GPU-hours, and ask before starting any job projected above its line in the budget table.
9. **Do not download licensed data yourself.** The human supplies corpora that need licence acceptance.
10. **Make stages resumable.** Work in shards, skip finished shards, fix seeds.

## Prerequisites the human supplies

The agent cannot start scaling until these are in place; the pilot needs only the first two rows and a GPU.

| Item | Needed for | Notes |
| --- | --- | --- |
| L2-ARCTIC v5.0 | Pilot, Stages 1 to 5 | Licence form on the corpus site. Must include the annotation TextGrids. |
| CMU ARCTIC speakers bdl, slt, clb, rms | Pilot, Stages 1 to 5 | The four US English speakers, free download |
| Sonos Voice Control Bias Assessment Dataset | Stages 1 to 6 | The paper says it is downloadable for academic and research use. Confirm the procedure and terms; this was not verified. |
| Matched Common Voice speaker-sentence subset | Stages 3 to 5 | Existing curated manifest |
| Fair-Speech | Stage 6 evaluation | Accept Meta's data agreement |
| CORAAL and EdAcc | Stage 6 evaluation | Free downloads; respect their licences |
| Hugging Face token | Model downloads |  |
| GPU | Everything | One GPU with 40 GB or more preferred; 24 GB works for all but Qwen2-Audio at full precision |
| Disk and memory | Everything | 400 GB free disk, 64 GB RAM |

Place each corpus unchanged under `data/raw/<corpus>/`. The agent treats that folder as read-only.

## Repository layout and environment

One package, one entry-point script per stage, one YAML config per run.

```text
asr-error-signals/
  configs/              one YAML per run (model, corpus, stage options)
  data/raw/             corpora as delivered, read-only
  data/manifests/       one parquet per corpus
  outputs/words/        word tables per model and corpus
  outputs/acts/         hidden-state shards
  outputs/probes/       fitted probes and metrics
  outputs/patching/     pair lists and restoration results
  outputs/reports/      stage reports, tables, figures
  src/aes/
    data/               loaders, manifest builders, splits
    decode/             whisper.py, ctc.py, qwen.py
    align/              normalization, word alignment, labels
    acts/               extraction and storage
    probes/             logistic probes, baselines, transfer
    patching/           pair mining, hooks, metrics, regimes
    confidence/         Stage 6 estimators
    stats/              bootstrap, mixed models
  tests/                acceptance tests, named by stage
  scripts/              stage_1_decode.py ... stage_6_confidence.py
```

**Environment.** Python 3.10 or newer; PyTorch 2 with CUDA; `transformers`, `torchaudio`, `jiwer`, `pandas`, `pyarrow`, `scikit-learn`, `statsmodels`, `wordfreq`, a TextGrid reader, `matplotlib`. Pin versions in a lock file and print them in every report.

**Conventions.** Whisper runs in half precision. Hidden states are stored as 16-bit floats. All audio is resampled to 16 kHz mono. Every script takes `--config` and `--shard`, writes to a temporary path, and renames on success.

```yaml
# configs/pilot_whisper_small_l2arctic.yaml
model: openai/whisper-small
corpora: [l2arctic, cmu_arctic]
decode: {num_beams: 1, do_sample: false, language: en, task: transcribe, max_new_tokens: 128}
acts: {variants: [pre, post], fixed_depths: [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0], sweep_fraction: 0.10}
seed: 13
```

Before writing hooks, print the module tree of the installed `transformers` Whisper implementation and confirm the names used in this plan (`model.model.encoder`, `model.model.decoder.layers[l].self_attn`, `.encoder_attn`, `.fc2`, `model.proj_out`). Names can change between versions.

## Data: corpora, manifest, groups and splits

Every corpus is converted to one manifest with the same columns, and every speaker is assigned to exactly one of three splits.

### Corpus roles

| Corpus | Role | Split assignment |
| --- | --- | --- |
| Sonos | Main corpus for group claims (Stages 3 to 6) | Its train and dev splits are development; its test split is confirmation |
| L2-ARCTIC + CMU ARCTIC | Pilot; patching; pronunciation-label validation | Per first language: one female and one male speaker to development, the other two to confirmation. CMU: bdl and clb development; rms and slt confirmation |
| Matched Common Voice subset | Gender comparison on parallel text | Speakers split 50/50 by hash |
| Fair-Speech, CORAAL, EdAcc | External evaluation | External only; never used for fitting |

Sonos's ethnicity labels exist only for 98 speakers in its test split, so ethnicity is evaluation-only.

### Manifest schema

```text
utt_id            unique string
corpus            l2arctic | cmu_arctic | sonos | cv_matched | fairspeech | coraal | edacc
speaker_id        unique within corpus
audio_path, start_s, end_s, duration_s
ref_text          verbatim reference as delivered
sentence_id       hash of normalized ref_text; identifies parallel text
split             development | confirmation | external
native            bool or null
first_language, dialect_region, gender, age_band, ethnicity   nullable strings
is_child          bool (Sonos ages 9 to 16)
has_phone_annotation   bool (L2-ARCTIC annotated subset)
slot_spans        Sonos only: word index ranges tagged artist, song or album
```

### Group definitions

- **Sonos:** eight dialect groups: Southern, Western, Inland North, New England, Mid Atlantic, Midland, LatinX, Asian. Adults are the primary analysis; children are analysed separately.
- **L2-ARCTIC:** native versus non-native is primary. First language is exploratory because there are only four speakers each.
- **Reference group:** for each model and corpus, the group with the lowest WER on development speakers. It is measured, not assumed.
- **Minimum size:** inferential claims need at least 20 speakers in a group. Smaller groups are reported descriptively.

### Audio preparation

1. Resample to 16 kHz mono.
2. Read-speech corpora are used one file per utterance.
3. CORAAL and EdAcc are cut at the corpus's own timestamps. Merge adjacent segments from the same speaker up to 28 seconds. Keep interviewee speech only in CORAAL.
4. Cap CORAAL at about 20 hours, sampled evenly across speakers. The cap is a config value.

### Acceptance tests

- Each speaker maps to one split; assert zero overlap.
- Every `sentence_id` in a parallel-text corpus has at least two speakers.
- Print speakers, utterances and hours per corpus, split and group. The human reviews this table before Stage 1 scales.

## Stage 1: Decode, align and label every word

Output: one table per model and corpus with a row for every hypothesis word, its confidence features, and whether it is correct.

### Whisper decoding

```python
enc = model.model.encoder(input_features)            # reused by Stage 2
out = model.generate(
    encoder_outputs=enc, language="en", task="transcribe",
    num_beams=1, do_sample=False, return_timestamps=False,
    max_new_tokens=128, output_scores=True, return_dict_in_generate=True)
```

- Greedy search, one pass, no temperature fallback, no prompt and no previous-text conditioning.
- Take token probabilities from the generation scores, which already include Whisper's token suppression.
- Per token, store: log-probability of the chosen token, entropy of the distribution, margin between the top two log-probabilities.

### Tokens to words

1. Drop special tokens. The decoder sequence starts with four prefix tokens (start, language, task, no-timestamps); keep their count, because Stage 2 positions are indexed in the full sequence.
2. A new word starts at any token whose text begins with a space, and at the first text token. Following tokens without a leading space belong to that word.
3. Record `tok_start` and `tok_end` for each word as indices in the full decoder sequence.

### Normalization and alignment

1. Normalize each word the same way in hypothesis and reference: Unicode NFKC, lowercase, strip punctuation except word-internal apostrophes. Drop words that become empty.
2. Keep corpus-specific rules in one file per corpus, for example removal of CORAAL transcription markup.
3. Align normalized word lists with `jiwer.process_words`.
4. Label each hypothesis word: hit is correct; substitution and insertion are wrong. Store the error type.
5. Write deletions to a separate table with the reference word and the index of the preceding hypothesis word.
6. As a cross-check, compute corpus WER with Whisper's standard English normalizer too. If the two WERs differ by more than one point, investigate before continuing.

### Word table columns

```text
utt_id, model, word_idx, word_raw, word_norm, tok_start, tok_end, n_tokens
label (1 correct, 0 wrong), error_type (hit | sub | ins), ref_word (for subs)
conf_min, conf_mean, conf_prod, conf_last      from token probabilities
ent_mean, ent_max, margin_min
word_freq (wordfreq Zipf), word_len, position_frac, is_name (Sonos slot_spans)
utt_duration, utt_n_words, speech_rate, snr_est
```

### wav2vec2 and Qwen2-Audio

- **wav2vec2:** greedy CTC decoding. Word boundaries come from the delimiter token. Each word's frame span runs from its first to its last non-blank frame. Confidence is the mean of the maximum frame posterior over those frames; also store mean frame entropy. Labels as above.
- **Qwen2-Audio (optional):** greedy generation with the ASR prompt from its model card. Group tokens into words with its own tokenizer. Labels as above.

### Acceptance tests

- **A1 sanity of error rates.** Whisper large-v3 on L2-ARCTIC should land near published figures: about 5% for non-native speakers and under 1% for US speakers on common-vocabulary sentences ([McGuire, 2025](https://arxiv.org/pdf/2503.06924)). The full prompt set has rarer words, so expect somewhat higher. Stop if non-native WER is above 15% or native WER above 3%.
- **A2 counts.** Hits, substitutions, insertions and deletions summed over the tables equal `jiwer`'s corpus totals.
- **A3 coverage.** Word token spans cover every text token exactly once.
- **A4 spot check.** Write 100 random aligned utterances per corpus to a review file for the human.
- **A5 group table.** Report WER per group, model and corpus, with speaker counts.

## Stage 2: Extract hidden states and run audio ablations

Output: for every hypothesis word, two hidden-state vectors per stored layer, plus a few scalars that say how much the audio mattered. Run this in the same GPU pass as Stage 1 so the encoder runs once per utterance.

### Teacher-forced pass

Let `S` be the full decoded sequence: four prefix tokens, the text tokens, then end-of-text.

```python
fwd = model(encoder_outputs=enc, decoder_input_ids=S[:, :-1], output_hidden_states=True)
H = fwd.decoder_hidden_states      # tuple of L+1 tensors, each [batch, T, d]
```

- `H[0]` is the embedding output and `H[k]` the output of decoder block k. The last entry has the final layer norm applied.
- The hidden state at index t predicts token `S[t+1]`.

### The two word states

For a word whose sub-tokens are `S[i..j]`:

| Name | Position | Meaning |
| --- | --- | --- |
| `pre` | index i - 1 | The state that predicts the word's first sub-token, before the model has committed to the word |
| `post` | index j | The state after the whole word has been consumed |

### What to store

Storing every layer for every word is too large, so store in two tiers.

1. **Sweep subset:** all layers, both states, for a random 10% of development utterances per corpus (cap 150,000 words per model). Stage 3 uses it to choose the layer.
2. **Everything:** both states at seven fixed depths, at fractions 0.25, 0.375, 0.5, 0.625, 0.75, 0.875 and 1.0 of decoder depth. For large-v3 these are layers 8, 12, 16, 20, 24, 28 and 32.

If Stage 3's best layer is not one of the seven, re-extract that single layer and say so in the report.

Format: per model and corpus, shards of at most 50,000 words. One `float16` memory-mapped array per layer and state, plus an index parquet mapping each row to `(utt_id, word_idx)`.

### Audio ablations

Two more teacher-forced passes on the same `S`, each with the encoder output replaced:

1. **Silence:** the encoder output for 30 seconds of digital silence, computed once per model.
2. **Average audio:** the mean encoder output over 1,000 random development utterances.

For each word and each ablation, at the `pre` position, add these columns to the word table:

```text
prior_lp_produced     log-prob of the produced first sub-token with audio ablated
prior_lp_reference    same for the reference word's first sub-token (substitutions only)
real_lp_reference     log-prob of the reference word's first sub-token with real audio
audio_dep             KL divergence from the real to the ablated next-token distribution
```

Apply Whisper's suppression mask to forced-pass logits before computing probabilities, so they match generation.

### wav2vec2

`output_hidden_states=True` gives 25 frame-level layers. Store the mean over each word's frame span at the same seven depth fractions, and all layers for the sweep subset. There is one state per word and no ablation.

### Acceptance tests

- **B1 forcing reproduces decoding.** The argmax of the forced-pass logits equals the hypothesis token at 99.9% of positions or more.
- **B2 logits agree.** Forced-pass log-probabilities match generation scores within half-precision tolerance on 100 utterances.
- **B3 row counts.** Stored rows equal word-table rows for every shard.
- **B4 ablation bites.** Mean log-probability of produced tokens is clearly lower under each ablation than with real audio.

## Stage 3: Word-level error probes (RQ1)

Question: can a linear classifier on one hidden state predict whether a word is wrong, and does it add anything beyond the model's own output probabilities?

### The probe

- Logistic regression on standardized features. Mean and standard deviation come from the training fold only.
- L2 penalty chosen from {1e-4, 1e-3, 1e-2, 1e-1, 1} by an inner speaker-grouped validation split.
- Balanced class weights. Fit on GPU in PyTorch with full-batch L-BFGS, at most 200 iterations.
- The positive class is "wrong".

### Protocol

1. **Layer sweep.** On the sweep subset, fit every layer and both states with 5-fold speaker-grouped cross-validation. Plot AUROC by layer. Choose one layer and state per model by mean development AUROC.
2. **Main fit.** Train on all development speakers at the chosen layer, with groups sampled equally. Evaluate on confirmation speakers, pooled and per group.
3. **Sentence control.** On parallel-text corpora, repeat with train and test sentences disjoint as well as speakers, so the probe cannot memorize sentences.

### Baselines, fitted on identical splits

| Name | Features | What it rules out |
| --- | --- | --- |
| B-out | conf\_min, conf\_mean, conf\_last, ent\_mean, ent\_max, margin\_min, n\_tokens | That the probe only re-reads the output distribution |
| B-lex | word\_freq, word\_len, position\_frac, is\_name, hashed word identity (65,536 buckets) | That the probe only learns which words are error-prone |
| B-ac | utt\_duration, speech\_rate, snr\_est | That the probe only detects bad audio |
| B-all | All of the above | The combined shortcut |
| Control task | Hidden state, with labels permuted within each word type | Probe capacity; AUROC should fall to about 0.5 |

The headline quantity is the incremental value of the hidden state: AUROC of (probe features plus B-out) minus AUROC of B-out alone, and the same against B-all.

### Metrics

- AUROC and area under the precision-recall curve, pooled and per group.
- Calibration slope and intercept after Platt scaling fitted on development speakers.
- 95% intervals from 1,000 speaker-clustered bootstrap resamples; paired resamples for differences between methods.

### Outputs

- `probe_metrics.parquet` with columns: model, corpus, layer, state, feature\_set, train\_group, test\_group, metric, value, ci\_lo, ci\_hi, n\_words, n\_errors.
- Figure: AUROC by layer for both states, per model.
- Figure: probe versus B-out per group on confirmation speakers.

### Acceptance tests

- **C1** Code asserts zero speaker overlap between train and test in every fit.
- **C2** Control-task AUROC is within 0.03 of 0.5.
- **C3** Rerunning with the same seed reproduces metrics to three decimals.

### Gate G1 (pilot)

On Whisper small with L2-ARCTIC and CMU ARCTIC confirmation speakers: does the hidden state add to B-out, with the interval excluding zero? Report the answer either way. If not, drop the claim that the model knows more than it shows, and carry B-out forward as the score for Stages 4 and 6.

## Stage 4: Cross-group transfer (RQ2)

Question: if an error probe is trained on one speaker group, how well does it work on another, and what kind of failure is it when it does not?

### Setup

- Groups: Sonos's eight dialect groups, adults only. In the pilot: native versus non-native on L2-ARCTIC and CMU ARCTIC.
- For each group, sample a training set from its development speakers. Equalize the number of wrong and correct words across groups to the smallest group's counts, and report those counts.
- Test on each group's confirmation speakers.
- Run at the chosen layer from Stage 3 and at all seven stored depths.
- If a group has fewer than 500 wrong words for a model, mark its results as low-powered. Expect this for large-v3 on the best-served groups; small and medium will have more errors.

### Measurements

1. **Transfer matrix.** T\[i, j\] is the AUROC of the probe trained on group i and tested on group j.
2. **Noise.** N(i, j) = T\[i, i\] - T\[j, j\]. The target group's own probe ranks its errors worse than the source group's own probe ranks its own. The signal is weaker for that group.
3. **Rotation.** R(i, j) = T\[j, j\] - T\[i, j\]. The target group loses this much by using the source group's probe instead of its own. The two add up: T\[i, i\] - T\[i, j\] = N(i, j) + R(i, j).
4. **Geometry.** Cosine similarity between the weight vectors of probes i and j, and between their difference-of-means directions. Compare against a split-half ceiling: train two probes on disjoint halves of one group's development speakers, 20 random halvings, and take the mean cosine.
5. **Shift.** AUROC ignores a constant offset, so measure shift separately. Fit Platt scaling on group i. On group j, report the calibration intercept and the flag rate and miss rate at the threshold that flags 10% of group i's words. Then refit only the intercept on 200 held-out words from group j and report how much of the gap closes.
6. **Distance.** For each pair, the distance between group centroids of mean-pooled encoder states at the middle encoder layer, scaled by pooled within-group standard deviation. Report the rank correlation of this distance with N and with R across pairs. This is exploratory.

### Controls

- **Parallel text.** Restrict test items to sentences spoken by confirmation speakers of both groups, with training sentences disjoint from them.
- **Random groups.** Reassign speakers to groups at random and rerun. N and R should be zero within their intervals.
- **Other architectures.** Compute T and N for wav2vec2, and for Qwen2-Audio if it was run.

### Outputs

- Heatmap of T per model and layer.
- Table of N, R, cosine similarities and shift per ordered pair, with intervals.
- One paragraph per model stating which of shift, rotation and noise dominates.

### Acceptance tests

- **D1** Training-set sizes are equal across groups; assert in code.
- **D2** T\[i, i\] agrees with the Stage 3 per-group AUROC within its interval when trained on the same data.
- **D3** The random-groups control gives N and R intervals that include zero.

## Stage 5: Speaker-contrast patching and error regimes (RQ3)

Question: when two people read the same sentence and the model gets a word right for one and wrong for the other, where in the decoder does the difference enter, and is the error driven by weak audio evidence or by the model's own expectations?

Whisper models only. Corpora: L2-ARCTIC with CMU ARCTIC, Sonos, and the matched Common Voice subset.

### 5.1 Canonical text and forced-prefix errors

1. For each `sentence_id` read by two or more speakers, collect the Stage 1 hypotheses whose normalized text equals the normalized reference. The canonical sequence `C` is the most frequent such token sequence. It is already in Whisper's own formatting. Skip sentences with no fully correct hypothesis.
2. For every speaker of that sentence, teacher-force `C`. For each word whose first sub-token is `C[k]`, the predicting position is t = k - 1.
3. The speaker is **wrong** at that word if the argmax at t is not `C[k]`. The speaker is **right** if the argmax is `C[k]` with probability 0.5 or more.
4. Report how many forced-prefix errors are also errors in free decoding, and the reverse.

### 5.2 Pairs

- An error instance is a sentence, a word, and a speaker B who is wrong there.
- For each instance choose up to two source speakers A from the reference group and up to two from B's own group, all right at that word. Tag each pair cross-group or within-group.
- Split instances into development and confirmation by B's speaker split and by a hash of `sentence_id`.
- Cap at 10,000 error instances per model per corpus, stratified by group.

### 5.3 Patching

Run A and B with teacher forcing on `C`. At every decoder layer, cache the three vectors each block adds to the residual stream:

| Component | Module output to hook |
| --- | --- |
| Self-attention | `decoder.layers[l].self_attn`, first element of the returned tuple |
| Cross-attention | `decoder.layers[l].encoder_attn`, first element of the returned tuple |
| Feed-forward | `decoder.layers[l].fc2` |

A patched run is B's forward pass with a hook that overwrites one component at chosen layers and positions with A's cached vector. Put all patches for one pair in one batch.

| Patch set | What is replaced | Purpose |
| --- | --- | --- |
| Single layer | One component at one layer, position t | Where the decisive information is read |
| Cumulative | Cross-attention at layers 1 to l, and at layers l to L, position t | Finds the depth range when the effect is spread over layers |
| Position-only ceiling | Cross-attention at all layers, position t only | How much arrives at the target position itself rather than through earlier tokens |
| Full ceiling | Cross-attention at all layers, all positions up to t | Must reproduce A's logits exactly |

The full ceiling works because both runs see identical text, so every difference between them enters through cross-attention. It is the main correctness test for the hooks.

**Metrics.** Let c be the correct token `C[k]` and b be B's argmax at t. The logit difference is LD = logit(c) - logit(b). Restoration = (LD\_patched - LD\_B) / (LD\_A - LD\_B). Exclude pairs whose gap LD\_A - LD\_B is below a minimum set on development pairs, starting at 1.0 logit, so the ratio stays stable. Also record whether the argmax flips to c, the change in output entropy, and the change in the Stage 3 probe score at the chosen layer.

**Controls.**

1. Within-group pairs, as the baseline for ordinary speaker variation.
2. Placebo source: a speaker who is right on a different sentence, patched at the same layer and position index.
3. Random vector: B's own vector plus a random direction with the same norm as the difference between A's and B's vectors.
4. Reverse: patch B's component into A's run and measure how much of A's logit difference is destroyed.

**Head level.** For the three layers with the highest single-layer cross-attention restoration on development pairs, patch each attention head alone. Replace that head's slice of the input to `encoder_attn.out_proj` at position t.

**Selection.** Choose layers and heads on development pairs. Report all numbers on confirmation pairs, then replicate on the second corpus.

### 5.4 Error regimes

This uses the ablation columns from Stage 2 and needs no new GPU passes.

- `prior_support` = prior\_lp\_produced - prior\_lp\_reference. Positive means that with the audio removed the decoder already prefers what it produced over the reference word.
- An error is **prior-completed** if prior\_support is positive and audio\_dep is below the development-set median. Otherwise it is **evidence-limited**. Report the continuous distributions as well, and the sensitivity of results to the cut-offs and to the choice of ablation.
- **Validation with pronunciation labels.** Parse L2-ARCTIC's annotation TextGrids. A word is deviant if any phone in its interval is tagged as a substitution, deletion or addition, and canonical otherwise. Among wrong words, test whether prior\_support is higher for canonical than for deviant words, with a mixed model that has a random intercept for speaker.
- **Group comparison.** Compare the share of prior-completed errors across groups with a speaker-clustered bootstrap. Report mean conf\_min by regime, to link regimes to overconfident errors.
- In Sonos, report name words and other words separately.

### Acceptance tests

- **E1** Full-ceiling restoration is 1.0 within 0.01 on every tested pair.
- **E2** Patching B's own vectors into B gives restoration 0 within 1e-4.
- **E3** Placebo and random-vector controls have mean restoration near zero; report their intervals.
- **E4** After each batch, hooks are removed and an unpatched run reproduces B's original logits.

### Gate G2 (pilot)

On Whisper small with 200 development pairs from L2-ARCTIC and CMU ARCTIC: E1 and E2 pass, and the best single-layer or cumulative cross-attention restoration exceeds the placebo with an interval excluding zero. Otherwise stop and report.

## Stage 6: A fairer confidence estimate (RQ4)

Question: does a confidence score read from hidden states, trained to protect the worst group, flag errors more evenly than the model's own confidence?

### Estimators

All are trained and calibrated on development speakers of Sonos, L2-ARCTIC, CMU ARCTIC and the matched Common Voice subset. None sees a group label as input.

| ID | Estimator | Role |
| --- | --- | --- |
| S1 | conf\_min from the output distribution | Raw baseline |
| S2 | S1 with Platt scaling | Calibrated baseline |
| S3 | B-out logistic model from Stage 3 | Best output-only score |
| S4 | Hidden-state probe, pooled training | Standard probe |
| S5 | S4 with groups sampled equally | Balanced probe |
| S6 | S4 trained to minimize the worst group's loss | Worst-group probe |
| S7 | S6 on hidden state plus B-out features | Combined |

For S6 and S7, keep one weight per training group, raise the weight of the group with the highest loss by an exponentiated-gradient step (step size 0.01), and minimize the weighted loss. Groups are the corpus's own group labels.

### Evaluation

1. **Leave one group out.** Within Sonos, train on seven dialect groups and test on the confirmation speakers of the eighth. Repeat for each group.
2. **External corpora.** Apply the development-trained estimators unchanged to Fair-Speech, EdAcc and CORAAL. No recalibration.
3. **Per-group metrics.** AUROC; calibration intercept and slope; and at a pooled budget that flags the lowest-confidence 10% of words, the share of the group's errors that are flagged and the share of its correct words that are flagged.
4. **Summaries.** Worst-group AUROC; the range of calibration intercepts across groups; the range of error-catch rates across groups.
5. Compare S6 and S7 against S2 and S3 with paired speaker-clustered bootstrap intervals.

### Acceptance tests

- **F1** No external corpus appears in any training or calibration loader; assert by corpus name.
- **F2** Feature matrices contain no group or speaker columns; assert by column name.
- **F3** With all groups merged into one, S6 reproduces S4 within numerical tolerance.

## Statistics and reporting

One primary outcome per research question is fixed in advance; everything else is labelled exploratory.

### Primary outcomes

|  | Primary outcome | Where |
| --- | --- | --- |
| RQ1 | AUROC of (hidden state plus B-out) minus AUROC of B-out | Whisper large-v3, Sonos adult confirmation speakers |
| RQ2 | Mean rotation R and mean noise N over cross-group pairs | Same |
| RQ3 | Peak cross-attention restoration minus placebo restoration; prior\_support for canonical versus deviant words | Sonos confirmation pairs; L2-ARCTIC annotated utterances |
| RQ4 | Worst-group AUROC of S6 minus that of S2 | Fair-Speech, EdAcc and CORAAL |

### Conventions

- The speaker is the unit of resampling. Use 1,000 bootstrap resamples and report 95% intervals. Use paired resamples when comparing methods on the same data.
- For key contrasts, also fit a mixed-effects logistic model of word correctness on score, group and their interaction, with random intercepts for speaker and sentence.
- Correct for multiple comparisons with Holm's method within each research question and model.
- Always report the counts behind a number: speakers, words and wrong words.

### What each stage delivers

- `outputs/reports/stage_N/report.md`: what ran, the config, data counts, metrics, each acceptance test as pass or fail, and any deviation from this plan with the reason.
- Tables as parquet and CSV. Figures as PNG and PDF.
- A final `results_summary.md` with one table per research question, and `scripts/run_all.sh` that reproduces every number from the manifests.

## Run order, gates and compute budget

The core plan needs about 72 GPU-hours on one A100-class GPU. Budget 150 GPU-hours to cover the pilot, debugging and reruns, and about 170 with the optional parts.

### Run order

| Step | What | Scope | Must pass before the next step |
| --- | --- | --- | --- |
| 0 | Manifests and splits | All delivered corpora | Data acceptance tests; the human reviews the count table. Check that every Sonos dialect group has at least 20 development speakers. |
| 1 | Pilot: Stages 1 to 5 end to end | Whisper small; L2-ARCTIC and CMU ARCTIC | A1 error-rate sanity, gate G1, gate G2 |
| 2 | Stages 1 and 2 at scale | Three Whisper models and wav2vec2; all corpora | Throughput benchmark within budget; B1 to B4 |
| 3 | Stages 3 and 4 | All models; Sonos is primary | C1 to C3, D1 to D3 |
| 4 | Stage 5 | Three Whisper models; Sonos, L2-ARCTIC, Common Voice subset | E1 to E4 |
| 5 | Stage 6 | Whisper models | F1 to F3 |
| 6 | Optional extras | Qwen2-Audio Stages 1 to 4 on a 50,000-utterance subset; HALAS once its licence is clear; Speech Accent Archive replication | Human approval |

### GPU-hours

| Job | Planning assumption | GPU-hours |
| --- | --- | --- |
| Stages 1 and 2, Whisper large-v3 | 270,000 utterances at 8 per second, times 1.6 for the forced pass, two ablation passes and writing | 15 |
| Stages 1 and 2, Whisper medium | About 2.5 times faster than large-v3 | 6 |
| Stages 1 and 2, Whisper small | About 6 times faster than large-v3 | 2.5 |
| Stages 1 and 2, wav2vec2-large | About 310 hours of audio, no padding to 30 seconds | 2 |
| Stage 3 probes, baselines, controls | 2,000 logistic fits at 20 seconds | 11 |
| Stage 4 transfer | 2,500 smaller fits at 10 seconds | 7 |
| Stage 5 patching, large-v3 | 20,000 error instances, 3 sources each, 382 patched decoder passes per pair, 400 passes per second | 16 |
| Stage 5 patching, medium | 290 passes per pair, 700 passes per second | 7 |
| Stage 5 patching, small | 158 passes per pair, 1,500 passes per second | 2 |
| Stage 6 | Small fits | 3 |
| **Core total** |  | **about 72** |
| Pilot, debugging, reruns | Equal to the core again | about 72 |
| **Budget to request** |  | **150** |
| Optional: Qwen2-Audio on 50,000 utterances | 1.5 utterances per second, plus probes | about 20 |

### How the estimate was built, and how far to trust it

- **Cost scales with utterance count, not audio hours.** Whisper pads every input to 30 seconds, so a 3-second command costs the encoder as much as a 30-second clip.
- **Counts.** About 270,000 utterances and 2.2 million words per model. Sonos, L2-ARCTIC and Fair-Speech counts are exact; EdAcc and CORAAL segment counts and all word counts are estimates.
- **Anchor.** A public benchmark transcribes 150 minutes with large-v3 in 98 seconds on an A100 with half precision and batch size 24 ([insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper)). That is about 3 full 30-second windows per second. These utterances produce roughly a tenth as many tokens, so 8 per second is assumed.
- **Uncertainty.** The decoding and patching rates are assumptions and could be off by a factor of two either way. That is why rule 8 requires a 500-utterance benchmark before every large job.
- **Levers if over budget.** Cap Sonos at 60,000 utterances stratified by group; halve the error-instance cap in Stage 5; run the transfer matrix at three depths instead of seven.

### Hardware

| GPU memory | What runs | Expectation |
| --- | --- | --- |
| 40 GB or more | Everything | The budget above |
| 24 GB | All Whisper models and wav2vec2 at smaller batch sizes; Qwen2-Audio only with 8-bit loading | Similar hours on a recent card, more on an older one |
| 16 GB | The pilot only | Not recommended for the full run |

One GPU is enough. Stages are sharded by model and corpus, so extra GPUs cut wall-clock time almost proportionally.

### Storage

| Item | Size |
| --- | --- |
| Hidden states at seven fixed depths, all models | about 220 GB |
| Sweep subsets, all layers | about 55 GB |
| Audio at 16 kHz, plus the raw corpora as delivered | 40 to 100 GB |
| Word tables, probes, patching results, reports | about 20 GB |
| **Total to provision** | **400 GB** |

If disk is tight, drop the `pre` or `post` state after Stage 3 picks one; that halves the largest item.

## Risks and mitigations

Three risks are most likely to change the paper: too few errors in the best-served groups, a probe that adds nothing beyond output probabilities, and unverified access to the Sonos corpus.

No part of this plan has been run. Every response below that changes a primary outcome, a split or a corpus is the human's decision; the agent reports and waits.

### Scientific risks

| Risk | How it shows up | Response |
| --- | --- | --- |
| Too few errors in the best-served groups | A group has fewer than 500 wrong words for Whisper large-v3, which errs on under 1% of native speakers' words in CMU ARCTIC | Mark those cells low-powered. The human may move the primary outcome to Whisper medium, but only before confirmation speakers are touched. Never pad with errors from another group. |
| The hidden state adds nothing (gate G1) | The interval for probe-plus-`B-out` minus `B-out` includes zero | Drop the claim that the model knows more than it shows. Run Stages 4 to 6 with `B-out` as the score; transfer and patching still stand. |
| Lexical shortcut | The probe's gain vanishes against `B-all` or under the sentence control; in Sonos the gain sits in artist and song names | Use the gain over `B-all` as the headline. Report name words and other words separately. |
| Group differences are really accuracy differences | The noise term N tracks the WER gap between groups | Report N beside the WER gap, split by error type. Treat rotation R as the group-specific part, and say so in the write-up. |
| Patching effect is diffuse or small (gate G2) | No single layer beats the placebo; cumulative curves rise slowly | Report a depth range from the cumulative patches instead of one layer. Fall back on the error-regime analysis. Do not add components to rescue the result. |
| Forced-prefix errors are not real errors | Low overlap between errors under teacher forcing and errors in free decoding | Restrict Stage 5 to instances that are wrong in both, and report the overlap. |
| The error-regime split is fragile | The silence and average-audio ablations disagree, or `prior_support` does not differ between canonical and deviant words | Report the continuous measures only. Drop the two-way labels and the claim built on them. |
| Confounded groups in Sonos | Gender and age are spread unevenly over dialect groups; the corpus authors found that dialect confounds gender | Adults are primary. Add gender and age band as covariates in the mixed model. Never interpret a raw group gap alone. |
| Narrow speech style | Sonos and L2-ARCTIC are read speech, and Sonos is music commands | Test on CORAAL, EdAcc and Fair-Speech. State this limit in every summary. |
| Noisy correctness labels | The A4 spot check shows spelling variants or name spellings counted as errors | The human reviews the 100-utterance file. Add corpus rules, rerun alignment, and report estimated label precision. |
| Training-data overlap | Whisper's training data is not public, so older corpora may be in it | Lead with Sonos, published in 2024 after these checkpoints. Flag older corpora in every report. |

### Engineering risks

| Risk | How it shows up | Response |
| --- | --- | --- |
| The plan is untested against the installed libraries | Hook names, `generate` arguments or hidden-state indexing differ from this document | Print the module tree first. B1 and B2 must pass. Pin versions and record every deviation. |
| Off-by-one in word positions | The `pre` or `post` state is taken one token off; probe AUROC is oddly low or the control task rises above 0.5 | In the pilot, check 20 utterances by hand, token by token. B1 and C2 guard the rest. |
| Hooks leak or hit the wrong batch row | Patched values persist after a batch, or land on another pair | E2 and E4 after every batch; the full ceiling E1 on every tested pair. |
| Half-precision instability | Restoration explodes when `LD_A - LD_B` is close to zero | Set a minimum gap on development pairs, starting at 1.0 logit. Rerun E1 in full precision on a sample. |
| Leakage across splits | The same speaker or sentence appears in training and test | Assertions C1, D1, F1 and F2, plus the sentence control. |
| Tuning past a failed gate | Thresholds or tests are changed until they pass | Ground rule 6. The human reads each stage report and its list of deviations. |

### Data, access and compute risks

| Risk | How it shows up | Response |
| --- | --- | --- |
| Sonos access is unverified | The download needs a request, or its terms forbid a planned use | The human confirms before step 2. Without Sonos, group claims shrink to native versus non-native and the study is much weaker; decide then whether to proceed. |
| Small Sonos groups in development | A dialect group has fewer than 20 adult development speakers; Asian and New England are the smallest groups in the test split | Before any model runs, replace the official split with a 50/50 speaker split stratified by group. Record the change. |
| Licence limits on outputs | L2-ARCTIC and CORAAL are non-commercial; Fair-Speech is evaluation-only; the HALAS licence is listed as unknown | Release code and aggregate results only. Keep audio, word tables and hidden states private. HALAS stays optional until cleared. |
| Throughput below the assumption | The 500-utterance benchmark projects more GPU-hours than a job's budget line | Ground rule 8. Apply the levers in the budget section in the order listed, then ask. |
| Disk overrun | Hidden-state shards approach 400 GB | Drop one word state after Stage 3 picks one. Lower the sweep fraction. |
| Sensitive attributes | Results about dialect, ethnicity or age are read as speaker deficits | Report per model and corpus. Describe gaps as model failures. Never train anything to predict a group label. |

## Reference links

The research case, hypotheses and prior-work comparison are in the companion doc, [Two Proposals on ASR Confidence Fairness](https://claude.ai/artifact/X9Lc361NaMxc16CpouREmb), under Proposal B.

**Corpora**

- Sonos Voice Control Bias Assessment: [paper](https://arxiv.org/html/2405.19342v1) and [analysis code](https://github.com/sonos/svc-demographic-bias-assessment)
- L2-ARCTIC: [corpus and licence](https://psi.engr.tamu.edu/l2-arctic-corpus/) and [documentation of the annotations](https://psi.engr.tamu.edu/l2-arctic-corpus-docs)
- [CMU ARCTIC databases](http://www.festvox.org/cmu_arctic/)
- Fair-Speech: [paper](https://arxiv.org/html/2408.12734v1) and [dataset page with terms](https://ai.meta.com/datasets/speech-fairness-dataset/)
- CORAAL: [overview](https://oraal.uoregon.edu/CORAAL) and [download site](https://lingtools.uoregon.edu/coraal/)
- EdAcc: [corpus site](https://groups.inf.ed.ac.uk/edacc/) and [paper](https://arxiv.org/abs/2303.18110v1)
- Optional: [HALAS dataset](https://huggingface.co/datasets/MatBar99/HALAS) with its [paper](https://arxiv.org/pdf/2606.23048), [Earnings-22](https://arxiv.org/pdf/2203.15591), and the [Speech Accent Archive](https://accent.gmu.edu)

**Models**

- Whisper: [small](https://huggingface.co/openai/whisper-small), [medium](https://huggingface.co/openai/whisper-medium), [large-v3](https://huggingface.co/openai/whisper-large-v3)
- [wav2vec2-large-960h](https://huggingface.co/facebook/wav2vec2-large-960h)
- Qwen2-Audio: [technical report](https://arxiv.org/abs/2407.10759)

**Methods this plan builds on**

- [Glazer et al., Beyond Transcription: Mechanistic Interpretability in ASR](https://arxiv.org/html/2508.15882v1): utterance-level quality probes and component patching in Whisper
- [Jasinski et al., Whisper ASR Hallucination Detection](https://arxiv.org/html/2606.23060v1): probing decoder states layer by layer
- [Herron et al., Demographic Unfairness in Phoneme-Level Embeddings](https://arxiv.org/abs/2604.22631): cross-group probe transfer, and bias versus variance
- [Bourrel et al., A Probe Shift Is Not a Fairness Fix](https://arxiv.org/pdf/2609.18533): why placebos and held-out confirmation are required
- [Heimersheim and Nanda, How to Use and Interpret Activation Patching](https://arxiv.org/abs/2404.15255)
- [Laptev and Ginsburg, entropy-based word confidence for CTC models](https://arxiv.org/abs/2212.08703v1)

**Numbers and tools used in the estimates**

- [McGuire, 2025](https://arxiv.org/pdf/2503.06924): Whisper large-v3 error rates on L2-ARCTIC and CMU ARCTIC
- [insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper): throughput anchor for the GPU estimate
- [jiwer](https://github.com/jitsi/jiwer): word alignment

Two methods are cited by name without a checked link: control tasks for probes (Hewitt and Liang, 2019) and the worst-group training objective (Sagawa et al., 2020).
