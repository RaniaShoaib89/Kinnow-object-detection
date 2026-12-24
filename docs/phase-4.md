# Phase 4: web app

## What I did
A FastAPI app with one upload page. It draws boxes and lists class and confidence, on CPU.

| Route | Purpose |
|---|---|
| `GET /` | Upload page |
| `POST /predict?conf=0.25` | Image in, JSON out |
| `GET /health` | Shows whether the model is loaded |

## Why
- **Black padding.** Roboflow padded the training images to a square with black. Ultralytics would use
  grey, so the app pads with black itself and maps the boxes back to the original photo.
- **Phone rotation** is applied before detection, so boxes line up with what you see.
- **Limits:** 10 MB, 50 megapixels, and JPEG, PNG or WebP only. A small file can decode to a huge image.
- **One prediction at a time.** A YOLO object is not safe to share between threads, so a lock guards it.
- **No model, no crash.** Without `best.pt` the app starts and `/predict` explains what is missing.
- **Image size comes from the weights,** so the 416 px model works without a code change.

## Checked
API tests pass using a stand-in for the model. I also uploaded a real, non-square photo through the page in a
browser with the stock COCO `yolo11n.pt`. The boxes lined up, and a broken file gave a clear message.
That only shows the app works: **the kinnow model has NOT been run in it yet.**

## What you need to do
Put `best.pt` in `models/`, then run `uvicorn app.main:app` and open http://localhost:8000.
