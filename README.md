# Kinnow condition detector

Upload a photo of kinnows and get boxes, a visible condition and a confidence for each fruit.
YOLO11n and FastAPI, running on CPU.

**It does not grade quality.** The dataset labels conditions (Healthy-kinnow, Fungal, Insect attack, Bruised),
not market grades.

## Results
The model has not been trained yet.

| Final test set | mAP50 | mAP50-95 | CPU latency |
|---|---|---|---|
| yolo11n | NOT RUN | NOT RUN | NOT RUN |

## What I found in the data
- Roboflow's split had no validation images, and 4 identical photos were in both train and test.
- 51 images were augmented copies made before upload, 6 of them in test.
- 47 images with no labels all show fruit, so they would have taught the model to ignore fruit.

I grouped copies with file hashes, shooting times and SIFT feature matching, then made a new split that keeps
each group together: 329 train, 72 val and 69 test images. See [docs/phase-1.md](docs/phase-1.md).

## Run the app
Tested with Python 3.14. You need trained weights at `models/best.pt`; they are not in this repo.
```
python -m venv .venv
.venv\Scripts\activate          # Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```
Open http://localhost:8000. For Docker, see [docs/deployment.md](docs/deployment.md).

## Train and evaluate
1. Put the Roboflow export in `Kinnow.v2i.yolov11/`.
2. Run `train.ipynb` in Colab or on a local GPU.

## Tests
```
pip install -r requirements-dev.txt
python -m pytest
```

## Layout
| Path | Contents |
|---|---|
| `scripts/prepare_data.py` | Data checks and leak-free split |
| `splits/` | Which split each image is in, and why |
| `train.ipynb` | Training and experiments |
| `scripts/evaluate.py` | Metrics, CPU latency and error analysis |
| `app/` | API and upload page |
| `docs/` | Notes for each phase, and deployment |

## Limits
Small dataset, photos from one season, and many background fruits without labels.
Bruised has only 14 boxes in the test set, so its score is a rough estimate.

## Credits
Kinnow dataset by Capstone Team on Roboflow, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
I merged and removed classes, excluded images and made a new split.
Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0: check its terms before commercial use.
