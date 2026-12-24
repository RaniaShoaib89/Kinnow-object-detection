import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evaluate as ev  # noqa: E402

A, B = [0, 0, 10, 10], [50, 50, 60, 60]


def test_iou():
    assert ev.iou(A, A) == 1
    assert ev.iou(A, B) == 0
    assert ev.iou(A, [5, 0, 15, 10]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("truth, preds, kinds", [
    ([("x", A)], [("x", A, .9)], ["correct"]),
    ([("x", A)], [("y", A, .9)], ["wrong class"]),
    ([("x", A)], [], ["missed"]),
    ([], [("x", A, .9)], ["false alarm"]),
    ([("x", A)], [("x", B, .9)], ["missed", "false alarm"]),
    ([("x", A)], [("x", A, .9), ("x", A, .8)], ["correct", "false alarm"]),  # duplicate box
    ([("x", A)], [("y", A, .9), ("x", A, .3)], ["correct", "false alarm"]),  # right class wins
])
def test_compare(truth, preds, kinds):
    assert [e[0] for e in ev.compare(truth, preds)] == kinds


def test_test_set_can_only_be_used_once(monkeypatch, tmp_path):
    for name in ("w.pt", "d.yaml"):
        (tmp_path / name).touch()
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "final_test.json").touch()
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--name", "again", "--final-test",
                                      "--weights", str(tmp_path / "w.pt"), "--data", str(tmp_path / "d.yaml")])
    with pytest.raises(SystemExit, match="already used"):
        ev.main()
