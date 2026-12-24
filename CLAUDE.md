# Kinnow quality detector

## Goal
A web app: upload a kinnow photo, get boxes, classes and confidence.
Portfolio project for AI engineer job applications.

## Data
Roboflow kinnow dataset (CC BY 4.0, credit Capstone Team).
558 images, 640x640, YOLOv11 format. Read class names from data.yaml;
don't assume them. If they aren't quality grades, say so clearly in the
docs and don't claim the app grades quality.

## Phases (run all without waiting for me)
After each, write docs/phase-N.md: what you did, why, results, problems,
and what I need to do. Commit and push, then continue.

1. Data check: class counts, bad labels, duplicates and augmented copies.
   Make a leak-free train/val/test split (augmented copies stay with
   their source, never in val or test).
2. Training: train.ipynb with yolo11n, including the phase 1 checks.
3. Evaluation: error analysis and experiments compared on val only.
4. App: FastAPI + simple upload page, running on CPU, loading best.pt.
5. Ship: tests, requirements.txt, Dockerfile, deployment guide, README.

## Metrics
mAP50, mAP50-95, per-class precision/recall and CPU latency.
Use the test set only for the final result.

## Rules
- Do not run train.ipynb or any training. I will run it myself.
- The notebook should run in Colab and locally with Jupyter on a GPU.
- If something needs data, an API key or a GPU you don't have, write the
  code, mark results "NOT RUN", list my steps and continue.
- Never invent results.
- Never commit API keys, the dataset or model weights.
- Keep it simple and explain decisions so I can defend them in interviews.