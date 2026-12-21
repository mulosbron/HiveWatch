"""Unit tests exercising the core defect fixes across HiveWatch modules."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_ensemble_detector_fails_closed_on_missing_or_invalid_model_paths(tmp_path):
    mod = _load_module("image_ensemble_detector", "06_image_tracking/image_ensemble_detector.py")

    bad_ext = tmp_path / "weights.bin"
    bad_ext.write_bytes(b"x")
    with pytest.raises(ValueError, match=r"\.pt"):
        mod.EnsembleDetector([str(bad_ext)])

    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        mod.EnsembleDetector([str(missing)])


def test_ensemble_merge_prevents_single_model_self_voting():
    mod = _load_module("image_ensemble_detector", "06_image_tracking/image_ensemble_detector.py")
    det = mod.EnsembleDetector.__new__(mod.EnsembleDetector)
    det.iou_thresh = 0.25
    det.min_vote = 0.5
    det.cross_class_iou = 0.45
    det.ensemble_method = "weighted_avg"
    det.weights = [0.34, 0.33, 0.33]

    # One model (weight 0.34 < 0.5) emits two overlapping boxes of class 0.
    same_model_preds = [
        {"bbox": [10.0, 10.0, 50.0, 50.0], "confidence": 0.90, "class": 0, "weight": 0.34, "model_idx": 0},
        {"bbox": [12.0, 12.0, 52.0, 52.0], "confidence": 0.80, "class": 0, "weight": 0.34, "model_idx": 0},
    ]
    assert det._merge(same_model_preds) == []

    # Two distinct models (0.34 + 0.33 = 0.67 >= 0.5) agree; extra duplicate from model 0 is ignored.
    multi_model_preds = same_model_preds + [
        {"bbox": [11.0, 11.0, 51.0, 51.0], "confidence": 0.85, "class": 0, "weight": 0.33, "model_idx": 1},
    ]
    merged = det._merge(multi_model_preds)
    assert len(merged) == 1
    assert merged[0]["class"] == 0
    # Weighted avg should use model 0's highest-conf box (0.90) + model 1 (0.85), not double-count model 0.
    expected_conf = (0.90 * 0.34 + 0.85 * 0.33) / (0.34 + 0.33)
    assert merged[0]["confidence"] == pytest.approx(expected_conf, rel=1e-6)


def test_image_process_fails_closed_on_missing_pv_model(tmp_path, monkeypatch):
    mod = _load_module("image_ensemble_detector", "06_image_tracking/image_ensemble_detector.py")
    dummy_pt = tmp_path / "bee.pt"
    dummy_pt.write_bytes(b"stub")

    class DummyYOLO:
        def __init__(self, path):
            self.ckpt_path = path
            self.names = {0: "bee", 1: "wasp"}

    monkeypatch.setattr(mod, "YOLO", DummyYOLO)

    args = argparse.Namespace(
        mode="single",
        models=[str(dummy_pt)],
        pv_model=str(tmp_path / "nonexistent_pv.pt"),
        input=str(tmp_path),
        output=str(tmp_path / "out"),
        conf=0.45,
        pv_conf=0.45,
        iou=0.25,
    )
    with pytest.raises(FileNotFoundError, match="Stage-2 pollen/varroa model not found"):
        mod.process_images(args)


def test_video_tracker_fails_closed_on_missing_pv_model_and_unopened_writer(tmp_path, monkeypatch):
    mod = _load_module("video_tracker", "07_video_tracking/video_tracker.py")
    dummy_pt = tmp_path / "bee.pt"
    dummy_pt.write_bytes(b"stub")

    class DummyYOLO:
        def __init__(self, path):
            self.names = {0: "bee", 1: "wasp"}
            self.predictor = None

    monkeypatch.setattr(mod, "YOLO", DummyYOLO)
    monkeypatch.setattr(
        sys,
        "argv",
        ["video_tracker.py", "--model", str(dummy_pt), "--pv-model", str(tmp_path / "missing_pv.pt")],
    )
    with pytest.raises(FileNotFoundError, match="Stage-2 pollen/varroa model not found"):
        mod.main()

    # Verify VideoWriter.isOpened() == False raises RuntimeError
    class DummyCap:
        def isOpened(self):
            return True

        def get(self, prop):
            return 64.0 if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT) else 10.0

        def release(self):
            pass

    class ClosedWriter:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(mod.cv2, "VideoCapture", lambda _p: DummyCap())
    monkeypatch.setattr(mod.cv2, "VideoWriter", lambda *a, **kw: ClosedWriter())
    args = argparse.Namespace(
        line_pos=0.5,
        trail_len=25,
        wasp_alert_frames=3,
        max_frames=1,
        tracker="bytetrack.yaml",
        conf=0.45,
        pv_conf=0.45,
        iou=0.45,
        imgsz=640,
    )
    with pytest.raises(RuntimeError, match="Cannot open video writer"):
        mod.process_video(DummyYOLO(str(dummy_pt)), None, str(tmp_path / "in.mp4"), str(tmp_path), args)


def test_train_prepare_yolo_split_rejects_partial_split(tmp_path):
    mod = _load_module("train", "03_model_training/train.py")
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    (lbl_dir / "classes.txt").write_text("bee\nwasp\n", encoding="utf-8")

    for i in range(10):
        (img_dir / f"img_{i}.jpg").write_bytes(b"jpg")
        (lbl_dir / f"img_{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Simulate an interrupted split: train has 1 image, val/test are empty
    partial_train = tmp_path / "yolo_dataset" / "train" / "images"
    partial_train.mkdir(parents=True)
    (partial_train / "img_0.jpg").write_bytes(b"jpg")

    with pytest.raises(RuntimeError, match="Incomplete split detected"):
        mod.prepare_yolo_split(str(tmp_path), seed=42, force_resplit=False)

    # Rebuilding with force_resplit=True succeeds cleanly
    yaml_path, classes = mod.prepare_yolo_split(str(tmp_path), seed=42, force_resplit=True)
    assert os.path.isfile(yaml_path)
    assert classes == ["bee", "wasp"]


def test_compare_and_delete_preserves_classes_txt(tmp_path):
    mod = _load_module("compare_and_delete", "02_custom_dataset/scripts/03_compare_and_delete.py")
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    (img_dir / "keep.jpg").write_bytes(b"jpg")
    (lbl_dir / "keep.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (lbl_dir / "orphan.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (lbl_dir / "classes.txt").write_text("pollen\nvarroa\n", encoding="utf-8")

    deleted = mod.delete_mismatched_files(str(img_dir), str(lbl_dir), {".jpg"})
    assert deleted == 1
    assert (lbl_dir / "classes.txt").is_file()
    assert (lbl_dir / "keep.txt").is_file()
    assert not (lbl_dir / "orphan.txt").exists()


def test_model_comparison_tracks_num_images_and_handles_unreadable_sample(tmp_path, monkeypatch):
    mod = _load_module("model_comparison", "05_model_comparison/model_comparison.py")
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    lbl_dir.mkdir()
    out_dir.mkdir()

    # Sample 0: corrupt/unreadable image
    bad_img = img_dir / "bad.jpg"
    bad_img.write_bytes(b"not-an-image")
    # Sample 1: valid image with 3 GT boxes
    good_img = img_dir / "good.jpg"
    cv2.imwrite(str(good_img), np.zeros((100, 100, 3), dtype=np.uint8))
    (lbl_dir / "good.txt").write_text(
        "0 0.2 0.2 0.2 0.2\n0 0.5 0.5 0.2 0.2\n1 0.8 0.8 0.2 0.2\n",
        encoding="utf-8",
    )

    class DummyBox:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = [SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(xyxy, dtype=float)))]
            self.conf = [SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.float32(conf)))]
            self.cls = [SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.float32(cls)))]

    class DummyModel:
        def __call__(self, img, conf=0.45, verbose=False):
            return [SimpleNamespace(boxes=[DummyBox([10.0, 10.0, 30.0, 30.0], 0.9, 0)])]

    monkeypatch.setitem(mod.CONFIG, "labels_dir", str(lbl_dir))
    monkeypatch.setitem(mod.CONFIG, "output_dir", str(out_dir))
    monkeypatch.setitem(mod.CONFIG, "debug", True)
    monkeypatch.setitem(mod.CONFIG, "debug_sample_size", 5)

    # Control time.time() so inference takes exactly 0.20s on the 1 readable image
    times = iter([100.0, 100.2])
    monkeypatch.setattr(mod.time, "time", lambda: next(times))

    results = mod.evaluate_models([("dummy", DummyModel())], [str(bad_img), str(good_img)])
    # Must divide by 1 image (0.20s), NOT 3 GT boxes (0.0667s)
    assert results["dummy"]["avg_inference_time"] == pytest.approx(0.20, rel=1e-6)
    assert (out_dir / "debug_info.txt").is_file()
