# Clipstral trajectory embeddings

This experiment asks whether a frozen embedding model arranges successive
Sokoban and Craftax observations along coherent trajectories, and how game
instructions or the recorded per-step intent change that geometry. It prepares
user-supplied trajectories, embeds them locally, and produces a shared PCA 2D
projection with quantitative diagnostics. No training or paid API is involved.

## Model and interpretation

The model is **Mistral Multimodal Embed / Clipstral**,
`mistralai/Mistral-Multimodal-Embed-1B` (1.24B parameters, 1024-dimensional
embeddings), pinned to revision
`38fe0971eb3944a1273f429338a9cf704f223bff` for weights, tokenizer and processor.
The first inference downloads and executes that pinned model's custom code.

Clipstral has independent image and text encoders. It does **not** condition its
vision tower on an instruction. Consequently, this study distinguishes text
encoding of an observation plus instruction from explicit **late fusion** of an
image vector and a separately encoded instruction. A video encoder would produce
one vector per clip; this experiment instead embeds individual observations so
that each trajectory has a path in the plot.

Sources: [model card and inference API](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B),
[pinned model revision](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/commit/38fe0971eb3944a1273f429338a9cf704f223bff),
[official release](https://mistral.ai/news/mistral-multimodal-embed/),
[official demo dependencies](https://github.com/mistral/mistral-multimodal-embed/blob/main/pyproject.toml).

## Environment and validation status

Use a separate environment so the model's dependencies do not change CaRL's
existing `uv.lock`, Torch version or ongoing experiments. The author's reported
test environment uses Python 3.13, CPU float32 or NVIDIA bfloat16, and
Transformers 4.57 among other versions. The following example is for CPU:

```bash
uv venv --python 3.13 .venv-clipstral
uv pip install --python .venv-clipstral/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-clipstral/bin/python -r requirements/clipstral.txt
```

For GPU, install the matching Torch/torchvision CUDA wheels using the
[PyTorch installation selector](https://pytorch.org/get-started/locally/) instead
of the CPU install command. All commands below run from the CaRL repository root
with this environment's Python; they do not install the whole CaRL project into
Python 3.13. On Windows, use `.venv-clipstral\Scripts\python.exe` instead.
`ffmpeg` and `ffprobe` are needed only for extracting recorded video frames.

The preparation, analysis and preview paths need only NumPy, Pillow, joblib and
Matplotlib. They import neither Torch nor simulators. A full model run needs the
weights and the optional inference environment. The model uses float32 on CPU;
CUDA uses bfloat16 where supported and float32 otherwise.

**Full inference with pretrained Clipstral weights has not been run as part of
this change.** The execution environment could not obtain the inference
dependencies. Unit tests, source inspection and real-source preparation do not
establish pretrained embedding quality or GPU compatibility. The hand-written
example below is plumbing data, not a research result.

## 1. Prepare Sokoban trajectories

The existing CaRL trajectory shard format is supported directly: a trusted
joblib dictionary or list of `[T, H, W, 7]` one-hot arrays. It uses CaRL's existing
seven-channel convention and the repository's 16x16 tile assets for RGB renders.
No renderer or simulator is substituted. Choose your actual shard path:

```bash
.venv-clipstral/bin/python -m scripts.run_trajectory_embeddings prepare \
  --source /path/to/your/sokoban-trajectories.joblib \
  --format sokoban-joblib --trust-pickle \
  --max-trajectories 8 --stride 4 --max-steps 128 \
  --output analysis/trajectory_embeddings/sokoban
```

`--trust-pickle` is required because joblib can execute code when loading. Only
use it for your own trusted shards. Preparation validates representation and
ordering, not transition legality or benchmark split membership. Original state
indices remain in `step`; `--max-steps` counts selected states after stride,
separately for each trajectory. An unannotated shard has no per-step intent:
those conditions are explicitly omitted, while observation and global-rule
conditions remain available.

The small `example.json` in this directory demonstrates the input format and
native rendering:

```bash
.venv-clipstral/bin/python -m scripts.run_trajectory_embeddings prepare \
  --source configs/icl/trajectory_embeddings/example.json \
  --format json \
  --output analysis/trajectory_embeddings/example
```

## 2. Prepare the public Craftax replay

The importer supports the public replay cited in the proposal:
[Roger Creus's blog](https://roger-creus.github.io/blog/astra-craftax-nethack/)
and [Astra Games: Craftax win](https://roger-creus.github.io/astra-games/#craftax-win/1).
It reads the real `meta.json` plus `chunk_NNN.json.gz` format. The published
winning trajectory contains 6184 decisions in 400-decision chunks. Metadata
and raw-byte SHA256 digests are retained. The source remains an external Astra
trajectory, not a Luna/PRI result.

Start with one chunk and a small sample. Omit `--max-chunks` to fetch the entire
trajectory; use `--replay-id` for another compatible public Craftax replay:

```bash
.venv-clipstral/bin/python -m scripts.run_trajectory_embeddings fetch-astra \
  --output analysis/trajectory_embeddings/astra-source \
  --max-chunks 1 --with-video
.venv-clipstral/bin/python -m scripts.run_trajectory_embeddings prepare \
  --source analysis/trajectory_embeddings/astra-source/meta.json \
  --format astra --stride 4 --max-steps 100 \
  --video analysis/trajectory_embeddings/astra-source/craftax-win.mp4 \
  --output analysis/trajectory_embeddings/astra
```

The public video is approximately 29 MB. `--with-video` and `--video` are
optional: without them, real observation text and recorded intents remain
available, while image conditions are omitted. No Craftax pictures are invented.
For the published replay, display time is `(tick + 0.5) / fps`, matching its
viewer. `step` is the decision index; `tick` stays separate because thinking
decisions can share a game tick.

Frame extraction selects the last video presentation timestamp at or before the
requested display time. A midpoint FFmpeg input seek would select the next
frame, so it must not be used to align observations. Repeated requested frames
are deduplicated and the extraction recipe is tied to the video content hash.

Public trajectory intents are retrospective annotations from the playing
agent. Any alignment with them is descriptive; they are not labels known to an
independent policy in advance. Recorded display frames can also contain overlays
or information differing from a policy's exact observation interface. Inspect
their content before interpreting cross-modal results.

## 3. Supply your own trajectories and instructions

Generic JSON/JSONL supports both domains. A step can contain an image, observation
text, or both, and an optional instruction. Relative image paths resolve against
the input file. A minimal JSONL record is:

```json
{"domain":"craftax","trajectory_id":"run-42","step":0,"observation":"Your recorded observation","image":"frames/000.png","instruction":"Collect wood while preserving health.","metadata":{"seed":42}}
```

JSON also accepts `{"records": [...]}` or
`{"trajectories": [{"domain": "sokoban", "trajectory_id": "level-A", "steps": [...]}]}`.
An instruction on a trajectory wrapper is inherited by its steps; a per-step
instruction overrides it. Sokoban steps may supply `state` as ASCII rows or a
one-hot board to obtain native RGB rendering. Craftax steps require actual image
files for the image modality. The format is detected by default; `--format json`
or `--format jsonl` makes the choice explicit. Generic video-backed steps can
provide `metadata.video_time_seconds` and use `prepare --video /path/to/video.mp4`.

Prepare each source separately. Repeat `--input` in the run command to combine
them; record IDs and `(domain, trajectory_id, step)` tuples must be unique.
Use different trajectory IDs for independent runs. Missing modalities and
instructions are counted explicitly instead of being silently invented.

Keep IDs, step numbers, outcomes and evaluation labels out of model-input text.
Explicit clocks or tick counters embedded in an observation can create trivial
temporal alignment. Public Craftax `T:` tick counters are removed from model-input
observations by default; `--keep-observation-clock` retains them as a declared
leakage control. Preserve the original counters in metadata. Instruction alignment must use
the intent associated with that observation, not an intent selected after seeing
a later successful outcome.

## 4. Preview, embed and analyse

First inspect the exact inputs and the number of unique encodings without
downloading any model weights:

```bash
.venv-clipstral/bin/python -m scripts.run_trajectory_embeddings run \
  --input analysis/trajectory_embeddings/sokoban/records.jsonl \
  --input analysis/trajectory_embeddings/astra/records.jsonl \
  --rules configs/icl/trajectory_embeddings/rules.json \
  --output analysis/trajectory_embeddings/clipstral-study --dry-run
```

Remove `--dry-run` to run the experiment. Add `--device cuda --batch-size 8` on
a compatible GPU, or `--device cpu --batch-size 2` for a smaller CPU batch.
`--image-size 448` uses aspect-ratio-preserving preprocessing; it must be a
multiple of 28. Reduce batch size if memory is constrained. Text is never silently
truncated: `--max-text-tokens` defaults to 2048 and excessive inputs raise a clear
error. `--offline` requires model files already present in the Hugging Face cache.

One model instance serves batches; do not launch many competing GPU replicas.
The content-addressed cache persists each completed batch and includes model
revision, image bytes, text, preprocessing, device, dtype and package versions.
Rerunning the same command resumes through the cache. A different experiment
recipe requires a fresh output directory; the shared cache remains reusable.

### Conditions

| Condition | Model input / construction |
|---|---|
| `observation_text` | Recorded observation text only |
| `rules_text` | One text anchor per domain, not repeated at every state |
| `observation_with_rules` | Game instructions + observation, encoded as one text |
| `instruction_text` | The recorded step's instruction alone |
| `observation_with_instruction` | Correct step instruction + observation, encoded as one text |
| `observation_with_shuffled_instruction` | Same-domain permuted instruction + observation |
| `image` | Native RGB render or recorded frame alone |
| `image_rules_fusion` | Normalised weighted sum of image and game-rule vectors |
| `image_instruction_fusion` | Normalised weighted sum of image and correct instruction vectors |
| `image_shuffled_instruction_fusion` | Same late fusion using the permuted instruction |

Select a subset with `--conditions image instruction_text image_instruction_fusion`.
Global game instructions come from `--rules`; they are distinct from per-step
intents. Edit the supplied rules JSON to test a different documented instruction.
The fusion is `normalize((1-w) * image + w * text)`, with declared
`--fusion-weight 0.5` by default. Normalisation matters: a constant concatenated
instruction disappears under within-trajectory centred PCA, while adding a
constant vector without normalisation merely translates/scales a trajectory.
Late fusion still does not establish causal instruction understanding.

The shuffled control permutes instruction assignments within each domain using
`--seed`. Unchanged or identical-text pairs are omitted and counted; compare
the common observation subset when interpreting differences. Temporal-order
shuffling is a separate control in the diagnostics.

### Outputs and interpretation

`run.json`, `rows.jsonl` and `embeddings.npy` retain the inputs, recipe and raw
1024D unit vectors. Checksums prevent accidentally analysing mismatched files.
The `analysis/` directory contains:

- `index.html`: standalone interactive PCA with domain/condition/trajectory
  filters, time-coloured paths and point inspection; no CDN is needed.
- `trajectories.png` and `trajectories.svg`: exportable panels with the same axes.
- `pca.npz`: fitted mean/components, explained variance and projected coordinates.
- `coordinates.csv`, `metrics.json` and `report.md`: machine-readable and readable
  diagnostics, including undefined/small-sample cases.

PCA is fitted **once** over the pooled comparable vectors. Connecting lines stay
within a trajectory and condition. The explained variance is shown: a compelling
2D path may still discard most of the original geometry. Domain and condition
mean offsets can dominate a pooled projection. To investigate one domain, run a
separate declared study and avoid comparing its axes numerically with the pooled
study.

Metrics are calculated in the original normalised embedding space: adjacent
versus temporally distant cosine similarity, temporal-lag/distance Spearman
correlation, nearest-neighbour continuity and a shuffled-order control. Image–
instruction alignment compares matched pairs against different same-domain
instruction texts, without testing a fused vector against a component already
included in it. Repeated frames, constant instructions and correlated pairs
limit interpretation; these are exploratory diagnostics, not significance tests
or evidence that a planner performs better. Pair correlation is sampled with
`--max-pairs`; nearest-neighbour diagnostics still cost quadratically within a
trajectory/condition, so sample very long archives before encoding.

Rebuild analysis without reloading Clipstral:

```bash
.venv-clipstral/bin/python -m scripts.run_trajectory_embeddings analyse \
  --input analysis/trajectory_embeddings/clipstral-study \
  --output analysis/trajectory_embeddings/clipstral-study/analysis
```

## Matched trajectory geometry study

`scripts.run_trajectory_geometry` extends this archive with local Qwen3-Embedding-0.6B, checked matching of causal window anchors, simple public-state baselines and full-space evaluation. It accepts prepared archive-format `records.jsonl` with public observations, episode identity, the original step unit and separate evaluation metadata. The `scripts.prepare_trajectory_geometry_records` entry point records source hashes for the local data, including the publicly released Astra episode. The study's run directory stores weight manifests, exact observation plans, cache files, full-space scores, shared PCA bases and local figures. Keep the actual data and model weights outside Git.

```bash
source analysis/icl/trajectory_embeddings/env.sh
P=analysis/icl/trajectory_embeddings
uv run --locked --offline --no-sync python -m scripts.run_trajectory_geometry \
  --model qwen --stage dry-run --input "$P/corpus/archive-v2/records.jsonl" \
  --output "$P/preview"
```

The paired run uses `scripts.supervise_trajectory_geometry` with the original study clock. The local study README describes both weight downloads, output phases, cache reuse, visual controls and the zero-budget environment. The mechanics-only arm uses `mechanics.json`.
