"""Phase 1: check the raw Roboflow export and build a leak-free dataset in data/.

    python scripts/prepare_data.py             # build data/ from the committed split
    python scripts/prepare_data.py --resplit   # recompute the split (about 2 minutes)

The raw folder is only read, never changed. Every decision is recorded per image in
splits/manifest.csv, so the split is the same on every machine.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MERGE = {"healthy-kinnow": "Healthy-kinnow"}  # same class, different capital letter
RARE = {"Unhealthy-kinnow", "black spot", "depresion"}  # 8, 1 and 1 boxes: too few to learn or measure
KEEP = ["Healthy-kinnow", "Fungal", "Insect attack", "Bruised"]
SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
MIN_INLIERS = 6  # points that agree on one transform; every pair at 6+ was checked by eye
BURST_SECONDS = 20  # shots this close together usually show the same fruit
SEED = 0


def source_name(filename):
    """Roboflow names files <original name>.rf.<hash>.jpg."""
    return filename.split(".rf.")[0]


def is_augmented(filename):
    return filename.startswith("augmented_")


def shot_time(filename):
    m = re.search(r"(20\d{6})_?(\d{6})", source_name(filename))
    return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S") if m else None


# ---------- load and check ----------

def load(raw):
    names = yaml.safe_load((raw / "data.yaml").read_text())["names"]
    missing = [c for c in KEEP + sorted(RARE) + list(MERGE) if c not in names]
    unknown = [c for c in names if c not in KEEP and c not in RARE and c not in MERGE]
    if missing or unknown:
        sys.exit(f"Class names changed. Missing: {missing}. No rule for: {unknown}.")
    items = {}
    for path in sorted(raw.glob("*/images/*.jpg"), key=lambda p: p.name):
        label = path.parents[1] / "labels" / f"{path.stem}.txt"
        boxes, problems = [], []
        for line in label.read_text().splitlines() if label.exists() else []:
            parts = line.split()
            if not parts:
                continue
            try:
                cls, box = names[int(parts[0])], tuple(map(float, parts[1:]))
                assert len(box) == 4 and min(box[2:]) > 0 and min(box) >= 0 and max(box) <= 1
            except (ValueError, IndexError, AssertionError):
                problems.append("invalid line")
                continue
            if box[2] * box[3] < 0.0005:
                problems.append("tiny box")
                continue
            if (cls, box) in boxes:
                problems.append("repeated line")
                continue
            boxes.append((cls, box))
        if not label.exists():
            problems.append("no label file")
        items[path.name] = {
            "path": path, "split": path.parents[1].name, "boxes": boxes, "problems": problems,
            "md5": hashlib.md5(path.read_bytes()).hexdigest(),
        }
    if not items:
        sys.exit(f"No images found in {raw}")
    return names, items


def raw_report(names, items):
    report = {"images": len(items), "class_names": names, "by_raw_split": {}}
    for split in ("train", "valid", "test"):
        mine = [i for i in items.values() if i["split"] == split]
        report["by_raw_split"][split] = {
            "images": len(mine), "no_boxes": sum(not i["boxes"] for i in mine),
            "boxes": dict(Counter(c for i in mine for c, _ in i["boxes"])),
        }
    same = defaultdict(list)
    for name, i in items.items():
        same[i["md5"]].append(name)
    groups = [g for g in same.values() if len(g) > 1]
    report["identical_file_groups"] = len(groups)
    report["identical_files_across_raw_splits"] = sum(len({items[n]["split"] for n in g}) > 1 for g in groups)
    report["augmented_copies"] = sum(map(is_augmented, items))
    report["label_problems"] = {n: i["problems"] for n, i in items.items() if i["problems"]}
    return report


# ---------- group copies ----------

def matching_points(files):
    """Yield (a, b, inliers) for image pairs that share the same scene.

    SIFT finds distinctive points, a ratio test keeps clear matches and RANSAC counts
    how many agree on one affine transform. Flipped copies are checked too.
    """
    import cv2
    import numpy as np

    cv2.setNumThreads(1)  # we already use one thread per task

    def features(path):
        grey = cv2.imread(str(path), 0)
        ys, xs = np.where(grey > 12)  # ignore the black padding and its edges
        mask = np.zeros_like(grey)
        mask[ys.min() + 4:ys.max() - 3, xs.min() + 4:xs.max() - 3] = 255
        out = []
        for img, msk in ((grey, mask), (grey[:, ::-1].copy(), mask[:, ::-1].copy())):
            points, desc = cv2.SIFT_create(nfeatures=250).detectAndCompute(img, msk)
            desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
            out.append((np.float32([p.pt for p in points]), desc))
        return out

    def compare(pair):
        a, b = pair
        best = 0
        for points_b, desc_b in feats[b]:
            points_a, desc_a = feats[a][0]
            dist, idx = cv2.batchDistance(desc_a, desc_b, cv2.CV_32F, normType=cv2.NORM_L2, K=2)
            good = dist[:, 0] < 0.75 * dist[:, 1]
            if good.sum() < 8:
                continue
            target = points_b[idx[good, 0]]
            cv2.setRNGSeed(SEED)
            _, inliers = cv2.estimateAffine2D(points_a[good], target, ransacReprojThreshold=4)
            if inliers is not None:
                best = max(best, len({tuple(p) for p in target[inliers.ravel() == 1].round().astype(int)}))
        return a, b, best

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        feats = list(pool.map(features, files))
        pairs = [(a, b) for a in range(len(files)) for b in range(a + 1, len(files))]
        return [r for r in pool.map(compare, pairs) if r[2] >= MIN_INLIERS]


def group_copies(items):
    """Give images that show the same scene the same group number."""
    names = list(items)
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            n = parent[n]
        return n

    def join(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    first = {}
    for n in names:
        keys = [("md5", items[n]["md5"]), ("source", source_name(n))]
        if is_augmented(n):
            keys.append(("augmented", n.split("_")[1]))  # augmented_<source number>_<copy>
        for key in keys:
            join(n, first.setdefault(key, n))
    timed = sorted((t, n) for n in names if (t := shot_time(n)))
    for (t1, a), (t2, b) in zip(timed, timed[1:]):
        if (t2 - t1).total_seconds() <= BURST_SECONDS:
            join(a, b)
    for a, b, _ in matching_points([items[n]["path"] for n in names]):
        join(names[a], names[b])
    numbers = {}
    return {n: numbers.setdefault(find(n), len(numbers)) for n in names}


# ---------- split ----------

def exclusion(name, item):
    if not item["boxes"]:
        return "no boxes but fruit is visible"  # all of these were checked by eye
    if any(c in RARE for c, _ in item["boxes"]):
        return "contains a rare class"
    return ""


def make_split(items, groups):
    import random

    rows, members = {}, defaultdict(list)
    for name, item in items.items():
        rows[name] = {"image": name, "group": groups[name], "split": "excluded", "reason": exclusion(name, item)}
        members[groups[name]].append(name)
    free = {}
    for g, mine in members.items():
        real = [n for n in mine if not is_augmented(n)]
        if len(real) < len(mine) and not real:
            for n in mine:  # its original could be in val or test and we would not know
                rows[n]["reason"] = rows[n]["reason"] or "augmented copy, original not found"
            continue
        usable, seen = [], set()
        # Of identical files keep one, preferring the one with more boxes.
        for n in sorted(mine, key=lambda n: (-len(items[n]["boxes"]), n)):
            if rows[n]["reason"]:
                continue
            if items[n]["md5"] in seen:
                rows[n]["reason"] = "identical copy"
                continue
            seen.add(items[n]["md5"])
            usable.append(n)
        if len(real) < len(mine):
            for n in usable:
                rows[n]["split"] = "train"
        elif usable:
            free[g] = usable

    # Greedy balanced split: rarest classes and biggest groups first, each to the split
    # that is furthest below its target for the classes in that group.
    def count(ns):
        c = Counter(MERGE.get(k, k) for n in ns for k, _ in items[n]["boxes"])
        c["images"] = len(ns)
        return c

    have = {s: count([n for n, r in rows.items() if r["split"] == s]) for s in SHARES}
    total = sum((count(ns) for ns in free.values()), Counter()) + have["train"]
    order = sorted(free)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda g: (-len(free[g]), min(total[c] for c in count(free[g]))))
    for g in order:
        c = count(free[g])
        need = lambda s: sum(v / total[k] * (1 - have[s][k] / (SHARES[s] * total[k])) for k, v in c.items())
        best = max(SHARES, key=need)
        have[best] += c
        for n in free[g]:
            rows[n]["split"] = best
    return list(rows.values())


def check_split(rows, items):
    """Stop if anything could leak between splits."""
    where, hashes = defaultdict(set), defaultdict(set)
    for r in rows:
        if r["image"] not in items:
            sys.exit(f"{r['image']} is in the manifest but not in the raw data. Is this version 2 of the dataset?")
        if r["split"] == "excluded":
            continue
        where[r["group"]].add(r["split"])
        hashes[items[r["image"]]["md5"]].add(r["split"])
        if is_augmented(r["image"]) and r["split"] != "train":
            sys.exit(f"Leak: augmented copy {r['image']} is in {r['split']}")
    if len(rows) != len(items):
        sys.exit("The raw data has images that are not in the manifest. Run with --resplit.")
    for kind, found in (("group", where), ("identical file", hashes)):
        bad = [k for k, s in found.items() if len(s) > 1]
        if bad:
            sys.exit(f"Leak: {kind} in more than one split: {bad}")


# ---------- write ----------

def build(rows, items, out):
    for part in ("images", "labels"):  # only folders this script creates
        shutil.rmtree(out / part, ignore_errors=True)
    for r in rows:
        if r["split"] == "excluded":
            continue
        item = items[r["image"]]
        images, labels = out / "images" / r["split"], out / "labels" / r["split"]
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item["path"], images / r["image"])
        lines = [f"{KEEP.index(MERGE.get(c, c))} " + " ".join(map(str, box)) for c, box in item["boxes"]]
        (labels / f"{item['path'].stem}.txt").write_text("\n".join(lines) + "\n")
    config = {"path": str(out.resolve()), **{s: f"images/{s}" for s in SHARES}, "names": dict(enumerate(KEEP))}
    (out / "kinnow.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def split_report(rows, items):
    out = {}
    for split in SHARES:
        mine = [r for r in rows if r["split"] == split]
        boxes = Counter(MERGE.get(c, c) for r in mine for c, _ in items[r["image"]]["boxes"])
        out[split] = {
            "images": len(mine), "groups": len({r["group"] for r in mine}),
            "augmented": sum(is_augmented(r["image"]) for r in mine), "boxes": {c: boxes[c] for c in KEEP},
        }
    out["excluded"] = dict(Counter(r["reason"] for r in rows if r["split"] == "excluded"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "Kinnow.v2i.yolov11")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits")
    ap.add_argument("--resplit", action="store_true")
    args = ap.parse_args()

    names, items = load(args.raw)
    manifest = args.splits / "manifest.csv"
    if args.resplit:
        rows = make_split(items, group_copies(items))
        check_split(rows, items)
        args.splits.mkdir(exist_ok=True)
        with manifest.open("w", newline="") as f:
            w = csv.DictWriter(f, ["image", "group", "split", "reason"], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        for split in SHARES:
            listed = sorted(r["image"] for r in rows if r["split"] == split)
            (args.splits / f"{split}.txt").write_text("\n".join(listed) + "\n", newline="\n")
    else:
        with manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        check_split(rows, items)
    build(rows, items, args.out)
    report = {"raw": raw_report(names, items), "clean_split": split_report(rows, items)}
    text = json.dumps(report, indent=2)
    if args.resplit:
        (args.splits / "report.json").write_text(text + "\n", newline="\n")
    print(text)
    print("OK: no group or identical file crosses splits, and augmented copies are only in train.")


if __name__ == "__main__":
    main()
