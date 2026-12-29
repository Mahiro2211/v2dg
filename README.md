# V2DG · Single-source building change detection

Train on LEVIR-CD and evaluate on WHU-CD. **V2 is the L2 branch** in the
[experiment notebook](levir_whu_local_hier.ipynb). The notebook is the source of
truth for the model, training, evaluation and ablations. [run.py](run.py)
executes its code cells in order from the terminal.

## Which code is which

| Group | Files | Methods |
|---|---|---|
| **Original method, unchanged** | [notebook](levir_whu_local_hier.ipynb), [run.py](run.py), [L2_baseline.json](L2_baseline.json), [check_baseline.py](check_baseline.py) | L0–L6 (V2 = L2) |
| **Our new method** | [state_cd.py](state_cd.py), [run_state.py](run_state.py), [label_swap.py](label_swap.py), [viz_state.py](viz_state.py) | M0, M2, F2. Controls: M2_rand, M2_all |
| **Methods we compare with** | [baselines.py](baselines.py), [run_compare.py](run_compare.py) | cos, probe, bswap, xattn, lora, cvit_s, cvit_b. `*_mix` adds our recombination. `upper` uses target labels |
| Shared tools | [backbones.py](backbones.py), [summarize.py](summarize.py) | Encoder switch, result tables |

The `main` branch holds the original method only. On `state-from-change` its code files are
identical to `main`, and `python check_baseline.py` verifies the reference settings. The new
scripts read the notebook without editing it. Results are separate too: `ch_local_hier/` for
the original, `ch_state/*/state_*` for ours, `ch_state/*/compare_*` for the compared methods.

## Model

A frozen DINOv2 ViT-B/14 reg4 produces a 32 × 32 grid for each date. The shared
decoder evaluates both temporal orders and takes the pixelwise maximum of
the two coarse logit maps. A shared RGB branch adds a residual at 256 × 256.
Only the encoder and the 114,385-parameter C_H detector are needed at inference.

During training, the detector learns two additional relationships between local
regions from different source tiles. Euclidean ranking separates changed from
unchanged regions. Within the unchanged class, HIER uses reciprocal top-5
neighbors from frozen features and 16 learnable proxies. The local projector,
proxies and queue are discarded after training.

```text
L2 = BCE + Dice + 0.10 * rank + 0.05 * (sample_HIER + 0.5 * proxy_HIER)
```

The ranking margin is 0.12. The HIER margin is 0.08. See [L2_baseline.json](L2_baseline.json)
for the reference settings.

| Notebook section | Entry points |
|---|---|
| 1–3 | Experiment settings, EdgeRefiner, ChangeHead, backbone, encode |
| 4–5 | local_pack, local_vectors, reciprocal, make_graph |
| 6–7 | Radial, rank_term, hier_term, auxiliary |
| 8–11 | Branch checkpoints, metrics, checks and train_seed |
| 12–16 | Evaluation, paired comparisons, diagnostics and export |

## Data and setup

Use Python 3.10+ and a compatible PyTorch / torchvision installation. For a GPU
run, install the appropriate CUDA build first. The historical full run used
PyTorch 2.15.0+cu132 and timm 1.0.32 with BF16 encoder inference. The weight
file is SHA-256 checked. If missing, the notebook attempts to download it.
Dataset images, generated features and model weights are excluded from Git.

```bash
python -m pip install -r requirements.txt
python check_baseline.py
export CD_DATA=/path/to/prepared_crops
export CD_DINO=/path/to/dinov2_vitb14_reg4.safetensors
CD_DEVICE=cpu CD_SMOKE=1 python run.py
```

The input must already contain aligned 256 × 256 RGB crops A and B with binary
masks encoded as 0/1 or 0/255. Each file stem must be shared by A, B and label.
The scanner visits all three folders in each dataset.

```text
$CD_DATA/
  LEVIR_CD/{train,val,test}/{A,B,label}/
  WHU/{train,val,test}/{A,B,label}/
```

The split is determined by the **file stem**. LEVIR uses train_train, val_val
and test_test prefixes followed by the tile ID and two crop coordinates
(e.g. val_val_10_4_0.png). WHU uses stems beginning with test_. The reference
checks expect 21,805 / 3,136 / 6,272 LEVIR pairs from 445 / 64 / 128 tiles
and 2,596 WHU pairs. Smoke mode checks this layout first, then selects
24 / 12 / 12 / 16 pairs and runs four epochs with one seed. Use smoke mode
only to check the pipeline. For a different dataset layout, adapt scan()
and the spatial grouping code before interpreting any metrics.

## Full experiment

```bash
CD_DEVICE=cuda CD_SMOKE=0 python run.py
```

Run from the repository root, or open the notebook in Jupyter and run all cells.
The default experiment trains all seven variants for 20 epochs with seeds 0, 1
and 2. The first three epochs are shared. Ranking starts at epoch 4 and the
hierarchy branches split from L1 at epoch 7. Select the earliest epoch with
the highest LEVIR validation F1, then evaluate at the fixed probability threshold
of 0.5. WHU was examined during earlier method development. Use a fresh holdout
for independent validation of new variants.

| Branch | Training objective or intervention |
|---|---|
| L0 (V0) | Segmentation only |
| L1 (V1) | L0 + Euclidean local ranking |
| **L2 (V2)** | **L1 + within-unchanged HIER** |
| L3 | L2 with neighbors permuted within each difficulty stratum |
| L4 | L2 with extra small-component anchors |
| L5 | L2 with online hard-negative mining |
| L6 | L2 with both L4 and L5 interventions |

Set CD_L_OUT to choose an output root (default ./ch_local_hier). Full caches can
take about 114 GiB. CD_L_CACHE sets the new feature directory. CD_CACHE,
CD_P_CACHE, CD_H_CACHE and CD_V_CACHE optionally point to existing feature
directories. CD_CACHE_ONLY=1 disallows recomputing missing features. Use trusted
local files for caches and checkpoints.

Run the same command to resume completed epochs. Use separate output roots for
concurrent jobs. Change VERSION when editing the algorithm to avoid reusing
incompatible state. The reference checker compares constants and hashes of
selected definitions, so intentional source edits may trigger a mismatch.

Look under ch_local_hier/full/local_*/ for report.zip, metrics_by_seed.csv,
paired_deltas.csv and seed_*/L2_best.pt. The state field contains the detector
and aux_state contains the training-only modules. To compare with a previous
V0–V2 run on the same split, set CD_V_METRICS to its metrics_by_seed.csv.
This optional file is read after evaluation only.

## Latent-state branches (experimental)

[run_state.py](run_state.py) trains L0 and L2 next to branches that learn a single-date
state from the change labels and recombine dates across scenes. It reads the notebook
without editing it, so L0 and L2 keep the same trajectory. Method, pilot evidence, branch
list and stopping rules are in [docs/state_from_change.md](docs/state_from_change.md).

```bash
python test_state_cd.py
CD_DEVICE=cpu CD_SMOKE=1 python run_state.py
CD_DEVICE=cuda CD_SMOKE=0 CD_TILES=16 python run_state.py
```

[label_swap.py](label_swap.py) keeps the photos fixed and changes only the change labels, to
test whether the learned state follows the label. See [docs/label_swap.md](docs/label_swap.md).

## Same-backbone comparisons

[run_compare.py](run_compare.py) trains competing DINOv2 detectors (linear probe, B_swap,
cross-attention, LoRA, ChangeViT) on the batches used by run_state.py, optionally with
cross-scene recombination added. `CD_BACKBONE` swaps the frozen encoder in both scripts, and
[summarize.py](summarize.py) reports paired gains. Commands, settings and known differences
from the published methods are in [docs/compare_baselines.md](docs/compare_baselines.md).

```bash
python test_baselines.py
CD_DEVICE=cpu CD_SMOKE=1 python run_compare.py
```
