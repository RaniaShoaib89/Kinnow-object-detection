# Phase 2: training notebook

**Status: NOT RUN.** There are no training results yet.

## What I did
`train.ipynb` works in Colab and in local Jupyter with a GPU. It runs the phase 1 checks, trains
three yolo11n models, compares them on val and copies the chosen one to `models/best.pt`.

## Why these choices
- **yolo11n:** the smallest YOLO11 model. The app runs on CPU and there are only 329 training images.
- **Pretrained on COCO:** 329 images are too few to learn general visual features from nothing.
- **Three runs, one change each:** baseline, 416 px input for speed, and gentler colour changes,
  because colour and dark marks are what separate these classes.
- **150 epochs with early stopping (30):** training stops when val stops improving.
- **Fixed seed and pinned Ultralytics version:** runs are easier to repeat. GPU results can still vary slightly.

## Checked
The notebook file is valid, every code cell parses and no outputs are saved in it. It has not been executed.

## What you need to do
1. **Colab:** open `train.ipynb` from GitHub, choose a GPU runtime and run the cells in order. Upload a zip
   of `Kinnow.v2i.yolov11` when asked. If the repo is private, the clone step fails, so make it public first.
   **Local:** install the CUDA build of PyTorch and open the notebook from the repo folder.
2. Keep `best.pt` and the `results/` files it gives you.
