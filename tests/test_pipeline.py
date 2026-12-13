"""Check shared partitions, prediction records, and archive integrity."""
import shutil
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from flowers.__main__ import main
from flowers.common import CLASSES, read_json, read_rows, sha256
from flowers.data import group_near_duplicates
from flowers.publication import cross_check
from flowers.resnet import load_backbone


def test_duplicate_groups_can_span_labels():
    rows = [
        {"path": "daisy/a.jpg", "label": "daisy", "phash": 0b000},
        {"path": "roses/b.jpg", "label": "roses", "phash": 0b001},
        {"path": "roses/c.jpg", "label": "roses", "phash": 0b011},
        {"path": "roses/d.jpg", "label": "roses", "phash": 0b1100000},
    ]
    candidates = group_near_duplicates(rows, 1)
    assert len(candidates) == 2
    assert len({row["group"] for row in rows[:3]}) == 1
    assert rows[3]["group"] != rows[0]["group"]


def test_smoke_pipeline(tmp_path):
    source = tmp_path / "data"
    results = tmp_path / "results"
    rng = np.random.default_rng(42)
    for label in CLASSES:
        directory = source / label
        directory.mkdir(parents=True)
        for index in range(20):
            image = Image.fromarray(rng.integers(0, 256, size=(40, 44, 3), dtype=np.uint8))
            image.save(directory / f"{index:02d}.png")
    shutil.copyfile(source / "daisy" / "00.png", source / "daisy" / "duplicate.png")
    (source / "roses" / "bad.jpg").write_bytes(b"unreadable")
    (source / "unlabeled.png").write_bytes(b"unknown label")

    base = ["--results", str(results), "--run-id", "smoke-check"]
    input_path = ["--data-root", str(source)]
    assert main(["prepare", *base, *input_path]) == 0
    run = results / "smoke-check"
    manifest = read_rows(run / "manifest.csv")
    assert len(manifest) == 100
    assert read_json(run / "dataset.json")["exclusions"] == {"exact_duplicate": 1, "unknown_label": 1, "unreadable": 1}
    by_group = {}
    for row in manifest:
        by_group.setdefault(row["group"], set()).add((row["split"], row["fold"]))
    assert all(len(splits) == 1 for splits in by_group.values())

    assert main(["classic", *base, *input_path, "--smoke", "--jobs", "2"]) == 0
    assert main(["resnet", *base, *input_path, "--smoke", "--device", "cpu", "--jobs", "2"]) == 0
    assert main(["package", *base]) == 0
    summary, smoke = cross_check(run)
    assert smoke and len(summary) == 8
    assert len(read_rows(run / "classic" / "cv_trials.csv")) == 35
    resnet = read_json(run / "resnet" / "config.json")
    assert resnet["trainable_backbone_parameters"] == 0
    assert resnet["trainable_head_parameters"] == 2565
    assert resnet["backbone_training"] is False
    assert len([row for row in read_rows(run / "resnet" / "epochs.csv") if row["stage"] != "refit"]) == 10
    archive = results / "archives" / "TF_Flowers_smoke-check.zip"
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert any(name.endswith("/events.out.tfevents.flowers.0001") for name in bundle.namelist())
        assert len([name for name in bundle.namelist() if name.endswith("/predictions.csv")]) == 8
    assert archive.with_suffix(".zip.sha256").read_text().split()[0] == sha256(archive)


def test_backbone_parameters_and_batchnorm_are_frozen():
    backbone = load_backbone(None, torch.device("cpu"), smoke=True)
    assert not backbone.training
    assert all(not parameter.requires_grad for parameter in backbone.parameters())
    assert all(not module.training for module in backbone.modules() if isinstance(module, torch.nn.BatchNorm2d))
