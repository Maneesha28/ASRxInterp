# Running the pilot on a CHPC interactive GPU node

These scripts run the whole pilot from one shell on an interactive GPU node. You do not need
to submit batch jobs. Every step writes a report, and the last step packs all results into
one archive that you can share for interpretation.

## Before you start

You need three things. The first is the two pilot corpora: L2-ARCTIC v5.0 (non-native
speakers) and CMU ARCTIC (four US speakers). The second is about 200 GB of scratch space.
The third is a GPU allocation; the scripts assume one large GPU (about 140 GB) and one GPU is
enough.

Open `chpc/settings.sh` and fill in the first block: your account, your partition, and the
gres name of the GPU. You can find these with `mychpc batch` and
`sinfo -p <partition> -o "%20N %40G"`. Everything else has working defaults.

## Step by step

**1. Start a tmux session on a login node, then get a GPU node.** The tmux session keeps your
work alive if your SSH connection drops. You can reattach later with `tmux attach -t aes`.

```bash
cd ~/ASRxInterp/asr-error-signals
tmux new -s aes
bash chpc/0_request_gpu_node.sh        # waits for the node, then gives you a shell on it
```

**2. Set up the Python environment once.** This creates the environment, installs the pinned
packages, downloads the four models, and runs the unit tests. It takes 10 to 20 minutes.

```bash
bash chpc/1_setup_env.sh
```

**3. Put the corpora in place and check them.** Copy the corpora unchanged into the scratch
folder shown by the script (by default `/scratch/general/vast/$USER/aes/data/raw`):

```
data/raw/l2arctic/ABA/{wav,transcript,annotation}/...       one folder per speaker (24)
data/raw/cmu_arctic/cmu_us_bdl_arctic/{wav,etc/txt.done.data} and the same for slt, clb, rms
```

CMU ARCTIC can also come from the Hugging Face copy `MikhailT/cmu-arctic`. That copy stores the
original WAV files inside parquet files. This command downloads the four speakers and writes
the layout above (about 450 MB):
`source chpc/settings.sh && aes_activate && python scripts/convert_hf_cmu_arctic.py --out $AES_RAW/cmu_arctic`.

L2-ARCTIC v5.0 arrives as one zip that contains one zip per speaker. Unzip those inner zips
too. Then run the check, which reads only and reports what is missing:

```bash
bash chpc/2_check_data.sh
```

**4. Run the experiments.**

```bash
bash chpc/3_run_pilot.sh
```

This runs everything described in the next section, in order. It prints progress to the
screen and also writes it to a log file. If the session ends early, run the same command
again. Finished steps are skipped, and decoding resumes from the last finished shard.

Before it uses the GPU, the runner runs a short check (`scripts/preflight.py`). The check
stops the run if a model's weights file is missing from the cache, or if any audio or
annotation file listed in the manifests is gone from disk. It also lowers the number of
data-loading workers to fit the CPUs your shell may use. Two CPUs are enough, but decoding is
slower with so few.

To start everything from zero, use `FRESH=1 bash chpc/3_run_pilot.sh`. This renames the old
`outputs` and `data/manifests` folders on scratch to `*_old_<time>` and rebuilds the
manifests. Nothing is deleted. Remove the old folders yourself once the new run looks right.

To run only the gated pilot first (Whisper small, about two to three hours), use
`MODELS="small" bash chpc/3_run_pilot.sh`. You can run the other models later with the full
command, and the finished steps will be skipped.

**5. Share the results.** The last step of the runner calls `chpc/4_collect_results.sh`, which
writes `/scratch/general/vast/$USER/aes/results/aes_results_<time>.tar.gz`. You can also run it yourself at any time.
Send me that file. It contains the reports, tables, figures, logs and an environment record.
It does not contain audio, hidden states, per-word tables or corpus transcripts.

## What runs, and what each part tells you

**Stage 0 builds the data tables.** It writes one manifest per corpus and assigns every speaker
to either the development split or the confirmation split. Development speakers are used to
choose settings and train probes. Confirmation speakers are held back for the final numbers.
Read `reports/stage_0/pilot_whisper_small/counts.csv` once to confirm the speaker counts.

**A1 checks that the recognizer behaves as published.** Whisper large-v3 transcribes the
pilot data, and the script compares its error rates with McGuire (2025). That paper reports
about 5% word error rate for non-native speakers and under 1% for US speakers. If the rates
are far off, the problem is usually in the text normalization, not in the model.

**Stages 1 to 6 are the planned pipeline.** They run for four models on the same data:
Whisper small (the plan's pilot model), Whisper medium, Whisper large-v3 (the plan's main
model), and wav2vec2 (a different architecture). Running all four answers a question the plan
cannot answer on the pilot alone: whether the findings depend on model size or architecture.

- Stage 1 transcribes every utterance, aligns it with the reference, and labels each word as
  correct or wrong. Stage 2 runs in the same pass and saves the decoder's internal state at
  every layer for every word.
- Stage 3 asks research question 1. A linear classifier (a "probe") reads one hidden state and
  predicts whether the word is wrong. The key number is how much the probe adds on top of the
  model's own output confidence. Gate G1 asks whether that gain is above zero.
- Stage 4 asks research question 2. A probe trained on one speaker group is tested on the other.
  The drop is split into "noise" (the signal is weaker for that group) and "rotation" (the
  signal points in a different direction for that group).
- Stage 5 asks research question 3. For two speakers reading the same sentence, it copies parts
  of the correct run into the wrong run to find which decoder layers carry the difference.
  Gate G2 checks that this works better than a placebo. The pilot uses 200 pairs. A second,
  larger run (`pilot_whisper_small_patchfull`) uses up to 3,000 error instances from both
  splits.
- Stage 6 asks research question 4. It trains several confidence scores, including one trained
  to protect the worst-off group, and compares how evenly they catch errors across groups.

**Stage 7 is new and exploratory.** It looks at the same question from other angles. It also
gives you a fallback if a gate fails. By default it uses only development speakers, with
speaker-grouped cross-validation, so the confirmation speakers stay untouched. The analyses
are:

- *Confident errors.* Among words the model was at least 90% sure of, the analysis asks
  whether the probe can still find the wrong ones. This is the sharpest test of "the model
  knows more than it shows". It can succeed even when the overall gain in Stage 3 is small.
- *Same-confidence comparison.* Words are grouped into ten bins of equal output confidence. The
  analysis then measures how well the probe ranks errors inside each bin. The model's own
  confidence cannot rank them there, so anything above 0.5 is information the output hides.
- *Error types.* This repeats the probe evaluation separately for substitutions (a wrong word
  in place of the right one) and insertions (an extra word).
- *Deletions.* Deleted words are never produced, so word-level probes cannot see them. This
  analysis asks whether the state right after a word predicts that the next reference word
  will be skipped.
- *Logit lens.* This reads each layer's hidden state as if it were the last layer, to see when
  the decoder settles on its word. For substitutions, it checks whether the correct reference
  word was the top prediction at an earlier layer and was then overridden. A higher rate of
  this "found then lost" pattern for one group would mean the model had the right answer for
  that group and discarded it.
- *Layer profile.* This measures probe quality at every layer and for every group, to see
  whether the error signal appears at the same depth for every group.
- *Nonlinear probe.* A small neural network is compared with the linear probe. If it is
  clearly better, part of the signal is not linear, and the linear transfer results in Stage 4
  understate what the hidden state contains.
- *Calibration and budgets.* This shows how well each confidence score's stated probability
  matches the real error rate per group. It also shows what share of each group's errors gets
  flagged when a fixed share of all words is sent for review.
- *Speakers.* This compares each speaker's word error rate with how well the probe works for
  that speaker. If probe quality simply falls as error rate rises, a group gap may be an
  accuracy effect rather than a group effect.

**Stage 7b adds two controls** that answer the two cautions from the Whisper-small pilot. It
reuses Stage 7's saved word scores, so it is quick.

- *Word identity.* Some words are simply misrecognized more often than others. A probe can
  learn that without knowing anything about the specific mistake. Stage 7b therefore adds a
  baseline that knows the word's identity, and a probe on the embedding layer, which holds
  little more than the word itself. It also measures how well each score separates right from
  wrong readings of the same word. Finally, it tests the probe on words whose type never
  appeared in training. If the probe still adds to output confidence in all of these, the
  hidden state knows about errors beyond which word it is.
- *Accuracy versus group.* Non-native speakers with low error rates looked like native
  speakers in the pilot. Stage 7b splits each non-native group at its median speaker WER. It
  compares the bands, compares groups at the same utterance error rate, and repeats Stage 4's
  noise and rotation split for the low-WER and high-WER halves. If the gap shrinks for the
  low-WER half, the group gap is mostly an accuracy effect.

**Stage 8 is the decisive test for the project's framing.** It needs no GPU and reads only
what Stage 1 saved. L2-ARCTIC annotators marked every mispronounced sound in about 150
utterances per speaker. Stage 8 takes the non-native words with no marked error, which were
pronounced correctly, and compares them with native readings of the same word in the same
sentence. It asks three questions. Are those words wrong more often? Are their errors more
often filled in by the language prior? And does the model use the audio less for them? If the
answers are yes, the model penalizes accent itself, not only mispronunciation. The report
ends with a plain verdict. Its intervals resample speakers and then their utterances, because
four native speakers alone are too few for a reliable interval.

**Stage 9 checks whether the recording setup explains the Stage 8 penalty.** All native
speakers come from CMU ARCTIC and all non-native speakers from L2-ARCTIC, which were recorded
differently. Stage 9 makes a copy of CMU ARCTIC that sounds like L2-ARCTIC's recordings: the
same average spectrum, the same background-noise level and the same loudness. It then decodes
only that copy and reruns Stage 8 with it as the native side. The L2-ARCTIC results are reused.
Run it with `bash chpc/5_channel_control.sh` on the GPU node, after the pilot runs are done.
The whole control takes under an hour. Each model's verdict is in
`reports/stage_9/l2chan_<model>/report.md`. If most of the penalty remains, the recording
setup does not explain it. Reverberation is not matched, and the report says so.

**Stages 10 and 11 ask where the penalty arises and whether it can be reduced.** Run both with
`bash chpc/6_where_and_fix.sh` on the GPU node, after step 5. They cover the Whisper models
only.

- *Stage 10* reads the decoder's saved hidden states through the logit lens. The logit lens
  applies the model's own output layer to an intermediate layer. It compares correctly
  pronounced non-native words with native readings of the same words, layer by layer. It uses
  only words whose earlier words were all right, so the text the decoder has seen is the same.
  If the gap is already there when the word first becomes readable, the decoder gets weaker
  evidence from the audio from the start. If the gap grows only in the last layers, the
  penalty arises late in the decoder.
- *Stage 11* multiplies the output of the decoder's cross-attention by a factor while decoding.
  Cross-attention is the step where the decoder reads the audio. A factor above 1 makes the
  decoder lean more on the audio, and a factor below 1 makes it lean less. It decodes the
  annotated L2-ARCTIC recordings and the matching native recordings once per setting, and then
  reruns the Stage 8 comparison. A useful fix lowers the penalty without raising native errors.
  The setting with factor 1 must reproduce Stage 8; the report checks this. Large-v3 takes
  about 1.5 hours.

**Stage 12 asks whether the penalty sits in the word or in its context.** Run it with
`bash chpc/7_splice.sh` on the GPU node, after step 5. It cuts a correctly pronounced
non-native word out of its recording and pastes it into another speaker's recording of the
same sentence, in place of that speaker's word. It does the same with a native word. Each word
goes into two native recordings, two non-native recordings, and back into its own recording.
If the same word audio is recognized worse inside an accented recording, the model reacts to
the speaker's accent, not only to the word. First the script finds every word's start and end
with a forced aligner, which uses wav2vec2 and the known transcript. It checks these times
against the L2-ARCTIC annotators' times. The verdict is in `reports/stage_12/splice_<model>/`.

Stage 7 also reports results by first language and by gender. These are descriptive only,
because L2-ARCTIC has four speakers per first language.

## The ACL batch: more speakers, a second dataset, a third model family

**Step 8 downloads the new data, on a login node.** Compute nodes have no internet, so run
`bash chpc/8_get_new_data.sh` on a login node. It does three things, and it skips whatever is
already there. First, it converts all 18 CMU ARCTIC speakers and writes three short clips per
new speaker to `$AES_OUTPUTS/listening`. Second, it downloads the Speech Accent Archive from
OSF (about 1.4 GB, licence CC BY-NC-SA 4.0). Third, it builds a separate Python environment
for VibeVoice-ASR at `$AES_SCRATCH/envs/vibevoice` and downloads the model (about 17 GB) to the
scratch Hugging Face cache. VibeVoice needs a newer transformers than the main environment.

**Then label the new CMU speakers by ear.** The corpus does not say which of its speakers are
native speakers of American English. Copy the clips to your laptop, listen, and fill in the
`native` column of `$AES_RAW/cmu_arctic/speaker_labels.csv` with yes, no or unsure. Only
speakers marked yes are used as extra natives.

**Step 9 runs the experiments, on the GPU node.** Run `bash chpc/9_new_experiments.sh`. It runs
five parts in this order, and `PARTS="..."` picks a subset:

- `data` cuts the archive readings into sentences, labels each word from the IPA
  transcriptions, and builds the manifests.
- `natives` reruns Stage 8 with all native CMU speakers, for each model.
- `saa` runs Stage 8 on the Speech Accent Archive, for each model.
- `stage13` runs the encoder-direction experiment on the Whisper models.
- `vibevoice` transcribes everything with VibeVoice-ASR, then runs Stage 8 and Stage 12 on it.

Then run `bash chpc/4_collect_results.sh` and send the bundle. If scratch has purged the
downloads, rerun step 8.

## Options

You set these as environment variables in front of the command. For example:
`STRICT=1 MODELS="small medium" bash chpc/3_run_pilot.sh`.

- `MODELS` chooses the pilot runs and their order. The default is
  `"small medium large_v3 wav2vec2"`.
- `STRICT=1` stops everything at the first failed test or gate, as the plan's ground rule 6
  asks. The default is `STRICT=0`. In that mode a failure is recorded, the run is marked "not
  gate-valid", and the other experiments continue. The ledger and the comparison show every
  failure either way.
- `RERUN=1` redoes steps that already finished. Decoding still reuses finished shards. To
  decode again from scratch, delete that model's folders under `outputs/words` and
  `outputs/acts`.
- `FRESH=1` starts from zero, as described in step 4.
- `SKIP_A1=1` skips the large-v3 sanity check.
- `FULL_PATCH_MODELS` lists the models that get the larger patching run. The default is
  `small`. Use `""` to skip it, or `"small medium"` to add medium.
- `CONFIRM_EXPLORE=1` runs Stages 7 and 7b once more, trained on development speakers and scored on
  confirmation speakers. Do this only after you have decided which exploratory results
  matter, because confirmation speakers should be used once.

To rerun single stages of one config, use `run_stage.sh`. For example,
`bash chpc/run_stage.sh configs/pilot_whisper_medium.yaml 3 4 7`.

## Time and disk

All estimates assume one 140 GB GPU and are rough. Each decode step first times 500
utterances and reports the projected time. No time limit is set, so no run is stopped for time.

- Whisper small: about 1 hour for decoding and about 1 to 2 hours for Stages 3 to 7.
- Whisper medium: about 1.5 hours for decoding and about 2 hours for the rest.
- Whisper large-v3: about 3 hours for decoding and about 3 to 4 hours for the rest. It may
  hit too few native errors for firm statistics, which the plan expects.
- wav2vec2: under an hour.
- The larger patching run for Whisper small: under an hour.

Hidden states for all layers take about 12 GB (small), 31 GB (medium), 51 GB (large-v3) and
15 GB (wav2vec2). All results, including the bundle, are written to scratch,
not to your home folder. Scratch files that nobody opens for 60 days are purged, so download
each bundle to your laptop soon after it is made.

## What to expect from tests and gates

Some acceptance tests may fail on real data for reasons worth reading rather than fixing:

- The normalizer cross-check in Stage 1 fails if our word error rate and Whisper's own
  normalizer differ by more than one point. Spelled-out numbers and hyphens are the usual
  cause. Read the A4 review file before deciding.
- Control task C2 in Stage 3 can fail because shuffling labels within each word type keeps
  each word's error rate. A probe that recognizes word identity can then score above 0.5. The
  report prints a within-type diagnostic next to it to help you judge.
- With only four native speakers, every native-group interval is wide. Native results in the
  pilot are descriptive.

Every failure is listed at the top of `reports/comparison/comparison.md`.
