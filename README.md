# ink3d-9um

Finding ink directly in native 8-9 µm 3D scans of Herculaneum scrolls, one ink value per voxel, without a traced sheet.

The open 3D ink model reads 2.4 µm scans, while most of the unread scrolls were scanned at 8.64-9.37 µm. This repository
has the pieces to work at that size: labels carried onto the coarse scans with measured accuracy, a trainer, a compact 3D
network, and a test on a scroll that no compared model was trained on.

<!-- RESULTS -->

## The test

PHerc. 0841 is the scroll the community keeps for validation. The organisers traced three pieces of it (`s1`, `s2`, `s3`
here; s1 and s3 share 7% of their papyrus) on the 9.37 µm scan and marked letters by hand.

- A pixel's reading is the smooth maximum of a model's logits within 4 voxels (37 µm) of the sheet.
- AUC is over all hand-marked pixels: 0.5 is guessing, 1 is perfect. Intervals are 95%, from resampling 0.6 mm squares.
- The traced sheet is used only to compare with the 2D hand marks. The 3D models never see it.
- The 2D readers (ink9um, reader-v3, reader-v4, argus-v3) are the organisers' published maps, scored on the same pixels.
  They are given the traced sheet as input, which makes their task easier. They are shown as the level to reach.
- `scripts/control_fine.py` runs the open 2.4 µm model on the real 2.4 µm scan of one part of s1.

## What did not work

- **Retraining the open 2.4 µm model on coarse scans** (`ft1`: scans enlarged 4x, 0.3 mm windows, 3D scribble labels)
  reached AUC 0.886 on a held-back slab of a training scroll and only 0.54-0.57 on PHerc. 0841. A held-back slab of a
  familiar scroll says little about a new one.
- **Trusting the canvas ratio of two copies of a sheet.** Mesh points are cell centres, so labels drawn on the fine canvas
  land 6-7 coarse pixels off. `ink3d/surface.py` fits the two meshes in space instead. Two published readings of the same
  sheet show the same offset.

## Run it

Python 3.11 to 3.13 and an NVIDIA card (16 GB for training). Scans are read chunk by chunk from the open data bucket.

```
uv sync
export INK3D_DATA=/path/to/cache PYTHONPATH=.

# ink probability for any box of an open 8-9 µm scan, as OME-Zarr lined up with the scan
python scripts/predict_volume.py SCAN_PATH out.zarr --model MODEL.pt --window 96 --um 9.366 --box Z0 Z1 Y0 Y1 X0 X1
```

To repeat the test: `fetch_sheets.py`, `prepare_sheet.py s1 20260220213127-w00` (then s2, s3), `predict_sheet.py s1 MODEL.pt
NAME 96`, `score_sheet.py s1 NAME pub_reader-v3`.
To repeat the training: `build_labels.py`, `build_labels_pooled.py`, `list_sheets.py`, `fetch_training_sheets.py`,
`fetch_taught.py`, `prefetch_sheets.py`, `train_sheets.py`.

## Training data

<!-- DATA -->

Never read during training or model choice: PHerc. 0841, and every 2027 Grand Prize scroll.

## Credits and licences

- Code: MIT. `third_party/stos` is the organisers' network code (MIT, ScrollPrize/villa).
- Scans, meshes, labels and published readings: Vesuvius Challenge open data, CC BY-NC 4.0. They are not copied here.
- `figures/` and the model weights are made from that data and are shared under CC BY-NC 4.0 too.
- Most of the code and text was written by an AI model (Claude, by Anthropic), directed and reviewed by the author.
