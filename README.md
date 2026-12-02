# SAR Flood Detection

Semantic segmentation of flood water in Sentinel-1 Synthetic Aperture Radar (SAR) imagery using a ResNet-34 U-Net trained on hand-labelled [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) tiles, paired with Google Earth Engine patch inference and interactive Folium export.

![Three held-out Sen1Floods11 tiles showing VV radar input, hand-labelled water mask, and model prediction](docs/predictions.png)

SAR radar penetrates dense monsoon cloud cover and darkness where optical imagery fails during flood events.

## Results and Evaluation Scope

| Metric / Item | Value |
|---|---|
| Best Validation IoU (Water) | **0.66** (epoch 100 of 100) |
| Dataset | 446 Sen1Floods11 hand-labelled tiles (`S1Hand` / `LabelHand`) |
| Architecture | U-Net with ResNet-34 encoder (`segmentation-models-pytorch`) |

**Methodology Note:** Checkpoint selection used the same validation split monitored during training (`sar_flood_resnet34_best.pth`). There is no separate held-out test split or Otsu thresholding baseline evaluated in the notebook, so `0.66` IoU should be read as an optimistic validation score.

## Pipeline

1. **Input Encoding:** Loads 2-band Sentinel-1 `VV` and `VH` backscatter tiles (`rasterio`), replaces NaNs, clips to `[-30.0, 0.0]` dB, and appends `(VV + VH) / 2` as a third channel to feed the standard 3-channel ResNet-34 encoder.
2. **Augmentation (Albumentations):** Applies horizontal flip (`p=0.5`), vertical flip (`p=0.5`), 90-degree rotation (`p=0.5`), and grid distortion (`num_steps=5`, `distort_limit=0.3`, `p=0.3`).
3. **Training:** `BCEDiceLoss` combining `BCEWithLogitsLoss` with Dice loss on sigmoid probabilities over raw logits; Adam optimizer (`lr=1e-4`), batch size `8`, `ReduceLROnPlateau`, and `100` epochs.
4. **Earth Engine Inference & Export:** Pulls `COPERNICUS/S1_GRD` IW scenes over a `10 km x 10 km` Indus River AOI in Sindh, Pakistan (August-September 2022), runs tiled inference using `sar_flood_resnet34_best.pth`, and maps predicted water masks in `EPSG:4326` via `folium`.

![Google Earth Engine Sentinel-1 VV patch beside predicted flood water mask](docs/earth-engine-inference.png)

## Repository Files

- `Indus_flood.ipynb` — End-to-end notebook covering Earth Engine data queries, Sen1Floods11 `gsutil` download, dataset/model definition, training, visualization, and map export.
- `sar_flood_resnet34_best.pth` — Saved U-Net ResNet-34 checkpoint (~93 MB).
- `clean_notebooks.py` — Utility script stripping widget/notebook metadata so GitHub renders `.ipynb` cleanly.
- `docs/` — Evaluation and inference preview figures.

## Setup and Usage

Python 3 with a CUDA-capable GPU is recommended for training. Running the Earth Engine cells requires authenticating against your own [Google Earth Engine](https://earthengine.google.com/) cloud project (`project_id` in Cell 1).

```bash
pip install torch segmentation-models-pytorch albumentations rasterio earthengine-api geemap folium matplotlib tqdm
```

Open `Indus_flood.ipynb` and run the cells in order—or load `sar_flood_resnet34_best.pth` directly in Cells 8-10 to run evaluation and Earth Engine inference without retraining.
