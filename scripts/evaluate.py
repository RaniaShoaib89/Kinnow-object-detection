"""Evaluate weights on val (default) or, once at the very end, on test.

    python scripts/evaluate.py --weights models/best.pt --name baseline
    python scripts/evaluate.py --weights models/best.pt --name final --final-test

Writes results/<name>_<split>.json. On val it also writes the error analysis and
annotated pictures of the worst images to runs/errors/<name>/.
"""
import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CONF, IOU = 0.25, 0.5  # what the app shows by default; the usual match threshold


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def compare(truth, preds):
    """Match predictions to labels and name each error.

    truth: [(class, box)], preds: [(class, box, confidence)].
    Same-class pairs are matched first, then leftovers that overlap a label
    count as "wrong class". Returns [(kind, true class, predicted class)].
    """
    preds = sorted(preds, key=lambda p: -p[2])
    used_t, used_p, events = set(), set(), []
    for same_class in (True, False):
        for pi, (pc, pb, _) in enumerate(preds):
            if pi in used_p:
                continue
            options = [
                (iou(tb, pb), ti) for ti, (tc, tb) in enumerate(truth)
                if ti not in used_t and (tc == pc) == same_class
            ]
            score, ti = max(options, default=(0, -1))
            if score >= IOU:
                used_t.add(ti)
                used_p.add(pi)
                events.append(("correct" if same_class else "wrong class", truth[ti][0], pc))
    events += [("missed", tc, None) for ti, (tc, _) in enumerate(truth) if ti not in used_t]
    events += [("false alarm", None, pc) for pi, (pc, _, _) in enumerate(preds) if pi not in used_p]
    return events


def read_labels(path, names, width, height):
    out = []
    for line in path.read_text().splitlines():
        c, x, y, w, h = line.split()
        x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        out.append((names[int(c)], [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return out


def analyse_errors(detector, images, names, out_dir, keep=20):
    from PIL import Image, ImageDraw

    totals, confusions, rows = Counter(), Counter(), []
    for path in images:
        image = Image.open(path).convert("RGB")
        label = path.parents[2] / "labels" / path.parent.name / f"{path.stem}.txt"
        truth = read_labels(label, names, *image.size)
        preds = [(d["class"], d["box"], d["confidence"]) for d in detector.predict(image, CONF)]
        events = compare(truth, preds)
        totals.update(kind for kind, _, _ in events)
        confusions.update(f"{t} -> {p}" for kind, t, p in events if kind == "wrong class")
        errors = Counter(kind for kind, _, _ in events if kind != "correct")
        rows.append((sum(errors.values()), path.name, dict(errors), image, truth, preds))
    rows.sort(key=lambda r: (-r[0], r[1]))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    for rank, (count, name, _, image, truth, preds) in enumerate(rows[:keep], 1):
        if not count:
            break
        draw = ImageDraw.Draw(image)
        for cls, box in truth:
            draw.rectangle(box, outline="lime", width=3)
            draw.text((box[0] + 4, box[1] + 4), f"label: {cls}", fill="lime")
        for cls, box, score in preds:
            draw.rectangle(box, outline="red", width=2)
            draw.text((box[0] + 4, box[3] - 14), f"model: {cls} {score:.2f}", fill="red")
        image.save(out_dir / f"{rank:02d}_{name}")
    return {
        "confidence": CONF, "iou": IOU, "totals": dict(totals), "wrong_class": dict(confusions.most_common()),
        "worst_images": [{"image": n, **e} for c, n, e, *_ in rows[:keep] if c],
    }


def cpu_latency(detector, images, runs=50):
    """Time what the app does per photo (padding + inference), excluding file decoding."""
    import platform

    import torch
    from PIL import Image

    loaded = [Image.open(p).convert("RGB") for p in images[:runs]]
    for image in loaded[:3]:
        detector.predict(image, CONF)  # warm-up
    times = []
    for i in range(runs):
        start = time.perf_counter()
        detector.predict(loaded[i % len(loaded)], CONF)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 1), "p95_ms": round(times[int(0.95 * runs) - 1], 1),
        "runs": runs, "threads": torch.get_num_threads(), "cpu": platform.processor() or platform.machine(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt")
    ap.add_argument("--name", required=True, help="label for this experiment")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "kinnow.yaml")
    ap.add_argument("--device", default="cpu", help="device for mAP only; latency is always CPU")
    ap.add_argument("--final-test", action="store_true", help="use the test set. Once, after every decision is made")
    args = ap.parse_args()
    split = "test" if args.final_test else "val"
    out = ROOT / "results" / f"{args.name}_{split}.json"
    for path in (args.weights, args.data):
        if not path.is_file():
            sys.exit(f"Not found: {path}")
    if args.final_test and (done := list(out.parent.glob("*_test.json"))):
        sys.exit(f"The test set was already used ({done[0].name}). Using it again to choose a model would bias it.")

    from ultralytics import YOLO

    from app.detector import Detector

    detector = Detector(args.weights)
    m = YOLO(str(args.weights)).val(
        data=str(args.data), split=split, imgsz=detector.size, device=args.device, workers=0,
        project=str(ROOT / "runs" / "val"), name=args.name, exist_ok=True, verbose=False,
    )
    names = m.names
    images = sorted((args.data.parent / "images" / split).glob("*.jpg"))
    report = {
        "name": args.name, "split": split, "images": len(images), "imgsz": detector.size,
        "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4),
        # Ultralytics reports P and R at the confidence that maximises mean F1 on this split.
        "per_class": {
            names[int(c)]: {
                "precision": round(float(m.box.p[i]), 4), "recall": round(float(m.box.r[i]), 4),
                "AP50": round(float(m.box.ap50[i]), 4), "AP50_95": round(float(m.box.ap[i]), 4),
            }
            for i, c in enumerate(m.box.ap_class_index)
        },
        "cpu_latency": cpu_latency(detector, images),
    }
    if split == "val":  # studying test errors would leak test into later decisions
        report["errors"] = analyse_errors(detector, images, names, ROOT / "runs" / "errors" / args.name)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
