"""Data split tests. They use the committed manifest, not the dataset."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data as pd  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    with (ROOT / "splits" / "manifest.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_committed_split_has_no_leaks(rows):
    groups = defaultdict(set)
    for r in rows:
        if r["split"] != "excluded":
            groups[r["group"]].add(r["split"])
        if r["split"] in ("val", "test"):
            assert not pd.is_augmented(r["image"])
    assert all(len(s) == 1 for s in groups.values())


def test_every_image_is_accounted_for(rows):
    assert len(rows) == len({r["image"] for r in rows}) == 558
    assert all(r["reason"] for r in rows if r["split"] == "excluded")


def test_split_lists_match_manifest(rows):
    for split in pd.SHARES:
        listed = (ROOT / "splits" / f"{split}.txt").read_text().split()
        assert listed == sorted(r["image"] for r in rows if r["split"] == split)


def row(image, group, split):
    return {"image": image, "group": group, "split": split, "reason": ""}


@pytest.mark.parametrize("second, md5", [
    (row("b.jpg", 1, "val"), "y"),            # same group, two splits
    (row("b.jpg", 2, "test"), "x"),           # same file, two splits
    (row("augmented_1_0.jpg", 2, "val"), "y"),  # augmented copy outside train
])
def test_leaks_are_caught(second, md5):
    items = {"a.jpg": {"md5": "x"}, second["image"]: {"md5": md5}}
    with pytest.raises(SystemExit, match="Leak"):
        pd.check_split([row("a.jpg", 1, "train"), second], items)
