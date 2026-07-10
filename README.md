# ssm-tracking

Charged-particle track reconstruction from raw detector hits using a
**bidirectional Mamba state-space model** backbone and a MaskFormer-style
set-prediction head. Built on PyTorch + Lightning. Supports the **TrackML**
(Kaggle) and **ColliderML** datasets through interchangeable, modular data
loaders that emit a common per-event format.

Track finding is framed as instance segmentation of the hit cloud: the model
receives every hit of one collision event and partitions them into tracks,
additionally regressing the helix parameters of each track.

---

## Table of contents

1. [Model architecture](#model-architecture)
2. [Repository layout](#repository-layout)
3. [Installation](#installation)
4. [Data](#data)
5. [Configuration](#configuration)
6. [Training](#training)
7. [Evaluation](#evaluation)
8. [Plotting](#plotting)
9. [Tests](#tests)
10. [Extending](#extending)

---

## Model architecture

The pipeline has four stages. One training example is one full collision
event (50k–85k pixel hits); there is no fixed-size batching.

```
hits (N, raw)                                  per-event, eta-sorted
   │
   ▼
HitEncoder            (N, 5) + region/layer embeddings ──► (N, d_model)
   │
   ▼
MambaBackbone         8 × bidirectional Mamba blocks   ──► (N, d_model)
   │
   ▼
TrackQueryHead        512–2048 learnable track queries ──► per query:
   │                                                       class logit,
   ▼                                                       hit-mask logits (N,),
Hungarian loss        one-to-one matching vs truth         5 helix params
```

### Input representation and the eta ordering

Each hit enters as:

- **5 continuous features** `[r/r_scale, cos φ, sin φ, z/z_scale, η/η_scale]`
  — azimuth encoded as cos/sin (no ±π discontinuity in the features), radius
  and z normalised by the subsystem envelope (200 mm / 1600 mm for pixels).
- **2 categorical features** — a *region* index (subsystem, e.g. pixel
  barrel vs. endcaps) and a *layer* index, both remapped to contiguous
  integers so the model code is dataset-agnostic. Each gets a 16-dim
  learned embedding.

**The ordering is the key design choice.** Mamba is a sequence model with no
permutation invariance — an implicit 1D ordering of the hits is required.
The data loaders sort every event by **signed pseudorapidity**
`η = arcsinh(z/r)` w.r.t. the detector centre (ascending: −z endcap →
barrel → +z endcap). A charged particle from near the origin travels at
roughly constant η, so its 4–10 hits land nearly adjacent in the sorted
sequence: the recurrent state only ever has to hold "the track patterns
currently passing through this η neighbourhood", a local, bounded amount of
information. The ordering is configurable (`data.hit_order: eta | phi`);
note φ is periodic, so tracks near ±π are split across the sequence ends,
while signed η has no seam.

### HitEncoder (`models/hit_encoder.py`)

Purely per-hit (no context): concatenate continuous features with the two
categorical embeddings (5 + 16 + 16 = 37 dims), then
`Linear → LayerNorm → GELU → Linear` to `d_model` (default 128).

### MambaBackbone (`models/mamba_backbone.py`)

Contextualisation in linear time. 8 residual blocks; each block:

1. Pre-LayerNorm.
2. Split the `d_model` channels in half. The first half is processed by a
   Mamba mixer scanning the sequence **forward** (η ascending); the second
   half by an independent Mamba scanning **backward** (sequence flipped,
   then un-flipped). Bidirectionality matters because a hit needs context
   from both η sides; the channel split keeps the parameter count equal to
   one unidirectional block of full width.
3. Concatenate the halves, dropout, add residual.

Each Mamba mixer is the standard selective SSM (state dim 16, local conv
width 4, ×2 inner expansion): a recurrence over the sequence carrying a
fixed-size state, where the input itself controls how much to remember,
forget, and write. Cost is **linear** in the number of hits — this is the
piece being studied as a replacement for O(N²) self-attention over the hit
cloud. The backbone assumes its input is already sorted and applies no
permutation of its own; it maps `(N, d_model) → (N, d_model)`.

### TrackQueryHead (`models/mask_head.py`)

MaskFormer/DETR-style set prediction — turns contextualised hits into
discrete tracks:

- `n_track_queries` **learnable query embeddings** (candidate track slots;
  choose comfortably above the max tracks per event).
- **4 decoder layers**, each performing bidirectional cross-attention:
  (a) queries attend to hits, (b) query self-attention (lets candidates
  coordinate and suppress duplicates), (c) hits attend back to queries
  (makes hit embeddings track-discriminative). Pre-LN + FFN + residuals
  throughout.
- **Prediction heads applied after every decoder layer**:
  - class head: 1 logit — "is this slot a real track?"
  - parameter head: 5 numbers — helix parameters `[d0, z0, θ, φ, q/p]`
  - mask head: query → 64-dim mask embedding, hit → 64-dim projection,
    **mask logit = dot product**, giving an `(n_queries, N_hits)` matrix.
    Row i thresholded at σ ≥ 0.5 *is* reconstructed track i.
- **Mask attention**: from layer 1 onward each query's cross-attention is
  restricted to the hits it predicted in the previous layer (detached;
  queries with empty masks fall back to attending everywhere). Each layer
  refines its own candidate track instead of re-scanning the event.

### Loss (`loss.py`)

Predictions are an unordered set; truth tracks are an unordered set. At
**every decoder layer independently**, a minimum-cost bipartite (Hungarian)
assignment decides which query is responsible for which truth track, using
the (no-grad) cost

```
cost[i,j] = − σ(class_i) − softIoU(mask_i, truth_mask_j) + 0.5·L1(params_i, params_j)/s
```

with `s = param_norm = [50 mm, 200 mm, π, π, 2 GeV⁻¹]`. On the matched
pairs, four weighted terms:

| term | weight | role |
|---|---|---|
| class BCE (matched=1, rest=0, unmatched ×0.1) | 2.0 | which slots are real tracks |
| mask Dice | 2.0 | set-overlap shape of each track |
| mask focal BCE (γ=2) | 100.0 | per-hit signal under extreme sparsity (~20 positive hits of ~60k) |
| parameter L1 (normalised) | 1.0 | helix parameter regression |

The per-layer losses are averaged (deep supervision — every decoder depth
gets direct gradient). The 100:2 focal:Dice ratio follows hepattn's working
tracking configurations: Dice alone has vanishing gradients on saturated
false positives; focal BCE keeps them alive while down-weighting the easy
negatives. Events with zero truth tracks use only the class term.

### What enters the model

All hits of the selected subsystem enter — including noise and hits of
sub-threshold particles. Selection cuts (`min_pt`, `min_track_hits`,
`charged_only`, …) only define the **labels**: hits of non-target particles
are labelled −1 ("no query should claim this"), so the model learns to
reconstruct in the presence of background rather than on cleaned input. All
hit counting (the `min_track_hits` cut, matching denominators, plots) is
done consistently within the selected subsystem only.

---

## Repository layout

```
pyproject.toml               package metadata, deps, console scripts
configs/
├── trackml_pixel.yaml       TrackML, pixel volumes 7/8/9
└── colliderml_pixel.yaml    ColliderML ttbar pu200, detectors 0/1/2
scripts/
└── submit_train.sh          Slurm submission (full training)
src/ssm_tracking/
├── config.py                dataclass configs, YAML + dotted overrides
├── data/
│   ├── event.py             common sample contract, eta/phi sort, labels
│   ├── trackml.py           TrackML loader (reads Kaggle zips directly)
│   ├── colliderml.py        ColliderML loader (parquet, LRU shard cache)
│   ├── collate.py           batch_size=1 collation
│   └── datamodule.py        LightningDataModule + dataset factory
├── models/
│   ├── hit_encoder.py       per-hit feature encoder
│   ├── mamba_backbone.py    bidirectional Mamba stack
│   └── mask_head.py         MaskFormer track-query decoder
├── loss.py                  Hungarian matching + Dice/focal mask loss
├── metrics.py               fast per-event IoU metrics (used during training)
├── matching.py              double-majority / perfect matching (evaluation)
├── module.py                LightningModule
├── train.py                 ssm-tracking-train
├── evaluate.py              ssm-tracking-eval
└── plotting.py              ssm-tracking-plot (mplhep)
tests/                       unit tests + data-gated integration tests
```

---

## Installation

Requires python ≥ 3.10 and a CUDA GPU (the Mamba kernels are CUDA-only).

```bash
# 1. torch FIRST, pinned to the range covered by prebuilt Mamba wheels:
pip install "torch>=2.6,<2.11"

# 2. the package (editable):
pip install -e .

# 3. Mamba CUDA kernels — torch must already be installed (their setup.py
#    imports it), hence the separate step with --no-build-isolation:
pip install -e ".[mamba]" --no-build-isolation
```

**Why the torch pin and the two-step dance:** `mamba-ssm` and
`causal-conv1d` ship prebuilt multi-arch wheels only for torch 2.6–2.10
(CUDA 11/12/13). Inside that range, step 3 downloads a wheel in seconds and
no GPU-architecture flags are ever needed. With a *newer* torch, their
setup.py silently falls back to compiling the CUDA sources — that requires
`nvcc` on PATH (`CUDA_HOME` set) and takes a long time (it targets ~9
architectures; if forced down this road, prune the `cc_flag` gencode list
in their `setup.py` to your GPU's compute capability).

Optional extras:

```bash
pip install comet-ml        # Comet experiment logging (or: pip install -e ".[comet]")
pip install -e ".[test]"    # pytest
```

> **Note for the current environment on this machine:** the `ssm_tracking`
> mamba env runs torch 2.13 with kernels compiled from source against that
> exact version. Do not run `pip install -e ".[mamba]"` there — it would
> downgrade torch and orphan the built kernels. Plain `pip install -e .` is
> safe.

---

## Data

Both loaders yield the **same per-event dict**, with hits sorted ascending
by `data.hit_order` (`eta` default, or `phi`):

| key             | shape  | description                                     |
|-----------------|--------|-------------------------------------------------|
| `hit_features`  | (N, 5) | `[r/r_s, cos φ, sin φ, z/z_s, η/η_s]`           |
| `hit_region`    | (N,)   | subsystem index (contiguous, 0-based)           |
| `hit_layer`     | (N,)   | layer index (contiguous, 0-based)               |
| `hit_eta`       | (N,)   | unscaled signed η                               |
| `hit_phi`       | (N,)   | unscaled φ ∈ (−π, π]                            |
| `hit_track_ids` | (N,)   | target track index in [0, T) or −1              |
| `track_params`  | (T, 5) | `[d0, z0, θ, φ, q/p]` per target track          |
| `n_hits`, `n_tracks`, `event_id` | () | scalars                        |

Target tracks are charged (ColliderML: also primary) particles with
`pT > min_pt` and ≥ `min_track_hits` hits **in the selected subsystem**.

**TrackML** (`data/trackml.py`) reads events directly out of the Kaggle zip
archives (`train_1..5.zip`) — no unpacking of the ~80 GB training set.
Pixel system = volumes 7 (endcap −z), 8 (barrel), 9 (endcap +z); layers
map to 0–6. TrackML provides no perigee parameters, so
`d0 = (vx·py − vy·px)/pT`, `z0 = vz` (straight-line approximations).

**ColliderML** (`data/colliderml.py`) reads the HuggingFace-layout parquet
shards with a per-worker LRU shard cache. Pixel system = detector codes 0
(endcap −z), 1 (barrel), 2 (endcap +z) — verified empirically, r < 175 mm;
codes 3–5/6–8 are the short/long strips. Layers map to 0–14. True perigee
`d0`/`z0` are provided.

Default locations (overridable via `data.data_dir`):

```
/ourdisk/hpc/ouhep/jburzyns/dont_archive/TrackML
/ourdisk/hpc/ouhep/jburzyns/dont_archive/ColliderML
```

---

## Configuration

Dataclass-backed YAML (see `src/ssm_tracking/config.py` for every field and
its default). Layout mirrors the dataclasses:

```yaml
experiment_name: my-run
data:      { dataset: trackml, min_pt: 1.0, hit_order: eta, ... }
model:     { d_model: 128, n_layers: 8, n_track_queries: 512, ... }
training:  { lr: 1.0e-4, max_epochs: 50, ... }
```

Any field can be overridden from the CLI with dotted `--set key=value`
pairs (values parsed as YAML, with numeric-string coercion so `lr=1e-4`
works):

```bash
ssm-tracking-train --config configs/trackml_pixel.yaml \
    --set data.max_events=500 model.d_model=256 training.lr=3e-4
```

Two dataset-coupled model fields must cover what the loader emits:
`model.n_regions` / `model.n_layer_ids` (TrackML pixel: 3 / 7; ColliderML:
3 / 15 — already set in the shipped configs).

---

## Training

```bash
# TrackML pixels
ssm-tracking-train --config configs/trackml_pixel.yaml

# ColliderML pixels
ssm-tracking-train --config configs/colliderml_pixel.yaml

# quick local sanity run
ssm-tracking-train --config configs/trackml_pixel.yaml \
    --set data.max_events=20 training.max_epochs=2 experiment_name=smoke
```

- **batch_size = 1**: each optimizer step is one full event (events vary
  48k–85k hits; a Mamba scan cannot mask event boundaries, so events are
  never packed). One epoch = one shuffled pass over the training split.
  For a larger effective batch use gradient accumulation.
- A 90/10 train/val split (seeded, `data.val_fraction`) is made from the
  training events; validation logs loss components plus fast per-event
  efficiency/fake/duplicate metrics.
- AdamW, linear warmup (`training.warmup_steps`), gradient clip 1.0,
  bf16-mixed precision, early stopping and top-3 checkpointing on
  `val_loss` into `checkpoints/<experiment_name>/`.
- **Set `model.n_track_queries` above the busiest event**: TrackML pixel
  events at `min_pt=1 GeV` reach ~1400 targets → use 2048.

**Logging.** Comet is used when available (`pip install comet-ml` and
`COMET_API_KEY` or `~/.comet.config`; project set by `comet_project`),
otherwise it falls back to TensorBoard under `runs/<experiment_name>/`.
Force the fallback with `--set logger=tensorboard`.

**Slurm.** A full-training submission script (1× L40S, all events, 2048
queries) is provided:

```bash
sbatch scripts/submit_train.sh     # edit CONFIG= inside to switch dataset
```

---

## Evaluation

The TrackML test set has no truth, so "testing" runs on the held-out
validation split (events never trained on):

```bash
ssm-tracking-eval \
    --checkpoint checkpoints/<run>/<best>.ckpt \
    --output eval_out \
    [--max-events 500] [--class-threshold 0.5] [--mask-threshold 0.5]
```

Model output is turned into **disjoint** reconstructed tracks by exclusive
hit assignment: queries with class score ≥ threshold are accepted, and each
hit goes to the accepted query with the highest mask probability for it
(if ≥ mask threshold, else unassigned). Two matching criteria are then
evaluated (`matching.py`):

- **Double majority (DM)** — reconstructed track and truth particle match
  if the particle owns a strict majority (>50%) of the track's hits **and**
  the track contains a strict majority of the particle's hits. One-to-one
  by construction.
- **Perfect matching (PM)** — the track's hit set equals the particle's hit
  set exactly (every hit found, none extra). Stricter; auxiliary
  diagnostic.

Reconstructed tracks are additionally classified as **fake** (no majority
particle) or **duplicate** (their majority particle is better covered by
another track). Outputs in `--output`:

```
particles.parquet   per truth track: event_id, pt, eta, phi, q, n_hits,
                    matched_dm, matched_perfect
tracks.parquet      per reco track: pred_pt, pred_eta, n_hits, matched_*,
                    is_fake, is_duplicate
summary.json        aggregate efficiencies / rates + thresholds used
```

---

## Plotting

Publication-style plots via **mplhep** with the **TrackML** experiment
label (ATLAS style base):

```bash
# from a real evaluation
ssm-tracking-plot --input eval_out --output plots --rlabel "pixel only"

# exercise the plotting code on generated toy data
ssm-tracking-plot --toy --input toy_eval --output toy_plots
```

Produces (PDF + PNG each):

| plot | content |
|---|---|
| `eff_vs_pt`    | DM & PM efficiency vs truth pT (log x) |
| `eff_vs_eta`   | DM & PM efficiency vs truth η |
| `eff_vs_nhits` | DM & PM efficiency vs truth hits on track |
| `rates_vs_pt`  | fake & duplicate rate vs reconstructed pT |
| `rates_vs_eta` | fake & duplicate rate vs reconstructed η |

All rates carry **Clopper–Pearson (68.3%) intervals**. Binning, the right
header label (`--rlabel`), and the label text live in
`src/ssm_tracking/plotting.py` (`make_all_plots`, `_label`); the experiment
name is the `EXPERIMENT` constant. `--toy` writes synthetic
particles/tracks parquet with realistic shapes (pT turn-on, η degradation,
low-pT fakes) into `--input` first — useful for iterating on style without
a trained model.

Examples of the current style are checked in under
[`docs/example_plots/`](docs/example_plots/):
[`toy/`](docs/example_plots/toy/) (generated toy data) and
[`smoke_test/`](docs/example_plots/smoke_test/) (a real evaluation of the
2-epoch TrackML smoke-test checkpoint — undertrained by construction, useful
as a reference for what the diagnostics look like at a failure mode).
Regenerate the toy set after style changes with:

```bash
ssm-tracking-plot --toy --input /tmp/toy_eval --output docs/example_plots/toy --rlabel "toy data"
```

| | |
|---|---|
| ![eff vs pt](docs/example_plots/toy/eff_vs_pt.png) | ![eff vs eta](docs/example_plots/toy/eff_vs_eta.png) |

---

## Tests

```bash
pytest            # 22 tests
```

- `test_event.py` — feature building, η/φ ordering, label construction,
  subsample/remap invariants (no data needed)
- `test_matching.py` — DM/PM criteria: strict-majority boundary (exactly
  half fails), fakes, duplicates, one-to-one property, exclusive assignment
- `test_model.py` — encoder/head/loss forward+backward on CPU; full
  model forward+backward on CUDA (skipped without a GPU)
- `test_datasets.py` — integration against the real TrackML / ColliderML
  files (skipped when the data directories are absent)

---

## Extending

- **Add the strip detectors**: extend `data.trackml_volumes` (e.g.
  13/17 barrels, 12/14/16/18 endcaps) or `data.colliderml_detectors`
  (3–8), enlarge `model.n_regions` / `model.n_layer_ids` accordingly, and
  widen `data.r_scale` / `data.z_scale` to the new envelope (full TrackML:
  r ≲ 1026 mm, |z| ≲ 3000 mm). Consider `data.max_hits` to cap event size.
- **New dataset**: implement a `Dataset` that emits the sample contract
  above (reuse the helpers in `data/event.py` — features, labels, sorting)
  and register it in `data/datamodule.py::build_dataset`.
- **Different ordering**: add a key in `event.py::assemble_event` (the sort
  is one `argsort`) and expose it via `data.hit_order`.
- **Backbone experiments**: `MambaBackbone` is self-contained with a
  `(N, d_model) → (N, d_model)` interface — alternative sequence mixers can
  be swapped in `module.py` without touching data, head, or loss.
