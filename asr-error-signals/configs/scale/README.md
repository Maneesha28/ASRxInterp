Scale configs (run-order steps 2-5). Do not run before the pilot gates pass and the human has
reviewed the Stage 0 count table. Sonos / Common Voice / external corpora need their manifests
(see src/aes/data/builders.py). Each config's `budget.stage12_gpu_hours` is its line in the
plan's budget table; the benchmark step stops (exit 3) if the projection is above it.
