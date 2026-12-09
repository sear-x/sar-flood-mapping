# SAR flood mapping

**In plain words:** during a flood the sky is usually cloudy, so ordinary satellite photos are
useless. Radar satellites (Sentinel-1) see through cloud. This project teaches a neural network to
spot water in radar images, checks honestly how well it does on places and floods it never saw,
and wraps it in a tool: give it an area and a date before and after a flood, and it returns a map
of the new flood water and its area in km².

On the 2022 Indus floods in Sindh, Pakistan, the tool maps **1,311 km² of new flood water** in a
4,632 km² area around Manchar Lake (an unvalidated estimate; see the caveats below).

![New flood water in Sindh, 2022-07-13 → 2022-08-30](docs/figures/sindh_2022_flood_map.png)

## Results

Scored on the official Sen1Floods11 splits. The model was chosen on the validation split only;
test and Bolivia were scored once afterwards. Water IoU (higher is better, 1 = perfect); "±" is
the spread over 3 training seeds.

| Method | Test (90 chips) | Bolivia: a flood never seen in training (15 chips) |
|---|---|---|
| Otsu threshold per chip | 0.210 | 0.349 |
| Otsu, one threshold from the training data | 0.327 | 0.592 |
| *Best possible single threshold (cheats: uses the answers)* | *0.457* | *0.618* |
| **U-Net, radar only (used by the tool)** | **0.654 ± 0.004** | **0.648 ± 0.050** |
| U-Net + elevation and slope | 0.666 ± 0.015 | 0.588 ± 0.105 |

- On new places from floods it has seen, the U-Net **doubles** the usable baseline and beats
  any possible single threshold.
- On the never-seen Bolivia flood its lead is **small** (0.648 vs 0.592) and about as large as
  the difference between seeds. That is the honest number to expect on a new disaster.
- Adding terrain did **not** reliably help, so the tool uses radar only.

Every number traces to `results/<run>/metrics.json`; the full tables (F1, precision, recall,
per-chip means, valid split) are in [`docs/results_table.md`](docs/results_table.md), and the
write-up with failure cases is in [`docs/REPORT.md`](docs/REPORT.md).

## Version history

This repository was rebuilt in 2026. The original college version (v1) is kept at the tag
[`v1-college`](../../tree/v1-college): one notebook with a ResNet-34 U-Net and Earth Engine
inference. Its 97 MB checkpoint file was removed from the history to keep the repository small; the
notebook, figures and README are unchanged.

v1 reported **0.66 IoU**. Re-reading its notebook shows that this was the IoU of the training
batches during training, over all 446 labelled chips (so the test and Bolivia chips were in its
training data), with the checkpoint saved whenever that training score rose. There was no
validation or test split and no baseline, and unlabelled pixels were counted as "not water". The
earlier README called it a validation score. It should not be compared with the numbers above;
the honest held-out equivalents are 0.654 (test) and 0.648 (Bolivia).

## What is in here

```
src/sarflood/
  data/          Sen1Floods11 download and splits, input channels, DEM (elevation, slope)
  baselines.py   Otsu per chip, global Otsu, best-threshold ceiling
  modeling.py    U-Net, masked loss, tiled prediction, checkpoints
  train.py       one experiment: train, pick on valid, score valid/test/Bolivia
  batch.py       runs configs/plan.yaml; skips finished runs, so it resumes after a crash
  metrics.py     IoU, F1, precision, recall that ignore unlabelled pixels
  report.py, figures.py
  mapping/       the flood-map tool: Planetary Computer search, 10 m UTM grid, change
                 detection, JRC permanent water, GeoTIFF, Folium map
app/app.py       local Gradio demo
configs/         one YAML per experiment, plan.yaml lists the runs
results/         small per-run files: metrics.json, config.yaml, per_chip.csv, history.csv
scripts/         Colab launch, heartbeat and result fetching
tests/           CPU tests on tiny synthetic rasters
```

## Use it

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/sear-x/sar-flood-mapping.git
cd sar-flood-mapping
uv venv --python 3.12
uv pip install -e ".[demo]"
```

**Map a flood.** This needs internet access but no account, since Planetary Computer data is
public. On first use the trained weights (49 MB) download automatically from the
[`weights-v2.0` release](../../releases/tag/weights-v2.0) and are checked against a SHA-256
checksum:

```bash
flood-map --bbox 67.55 26.25 68.30 26.80 --pre 2022-07-17 --post 2022-09-03 --out outputs/sindh_2022
```

It picks the Sentinel-1 passes closest to each date (preferring full coverage of the box, and the
same orbit before and after), and writes `flood_map.tif` (0 dry, 1 new flood water, 2 water before
and after, 255 no data), `summary.json` with the km², `preview.png` and an interactive `map.html`.
A 10 × 10 km box takes under a minute on a laptop CPU.

**Demo:** `python app/app.py`, then open http://127.0.0.1:7860. Enter an area and two dates and
you get the flood overlay, the area in km², an interactive map and the GeoTIFF.

**Reproduce the experiments:**

```bash
uv pip install -e ".[dev]"        # adds pytest and ruff
sarflood-download                 # 446 chips + official splits over HTTPS (~700 MB)
sarflood-dem                      # Copernicus DEM elevation and slope per chip
sarflood-batch                    # every run in configs/plan.yaml (GPU strongly advised)
sarflood-report --order otsu_chip otsu_global vv_threshold_oracle unet_s1 unet_s1_dem
sarflood-figures --run runs/unet_s1__seed42 --otsu-run runs/otsu_chip__seed0
sarflood-evaluate --checkpoint models/unet_s1.pt   # re-score saved weights
```

The reported runs were trained on a Google Colab T4 GPU (about 11 minutes per U-Net) with
`scripts/colab_remote.sh`. Tests and lint: `pytest -q` and `ruff check src tests app`.

**Weights.** The tool and demo look for weights in this order: `--model`, then `$SARFLOOD_MODEL`,
then `models/unet_s1.pt`, then the download cache (`~/.cache/sarflood/`). Your own training run
writes `runs/unet_s1__seed42/model.pt`; copy it to `models/unet_s1.pt` to use it instead.

## Caveats

- **The Sindh areas are not validated** against a reference flood map; they are model estimates.
- The model was trained on Sentinel-1 GRD sigma0 from Earth Engine, while the tool reads
  terrain-corrected RTC gamma0 from Planetary Computer, which is about 1 dB brighter. Water stays
  far darker than land, but the inputs are not identical.
- The model under-detects shallow or vegetated flood water (see the failure cases in the report),
  so flooded area is more likely under- than over-stated in farmland.
- Bolivia is one event and 15 chips; its scores vary a lot between seeds.

## Data and credits

- Sen1Floods11: Bonafilia et al., "Sen1Floods11: a georeferenced dataset to train and test deep
  learning flood algorithms for Sentinel-1", CVPR Workshops 2020. Public bucket `gs://sen1floods11`.
- Sentinel-1 RTC, Copernicus DEM GLO-30 and JRC Global Surface Water via
  [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/).
- Model code: [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
