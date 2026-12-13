"""Fit a five-class linear head on frozen, ImageNet-pretrained ResNet-18 features."""
from concurrent.futures import ThreadPoolExecutor
import os
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import ResNet18_Weights, resnet18

from .common import CLASSES, FOLDS, SEED, WEIGHTS_URL, append_row, environment, metrics, sha256, write_json
from .data import load_rgb, partition
from .evaluation import append_summary, fold_summary, prediction_records, write_evaluation

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
FEATURE_DIM = 512


def load_backbone(weight_file, device, smoke=False):
    torch.manual_seed(SEED)
    backbone = resnet18(weights=None)
    if weight_file is not None:
        state = torch.load(weight_file, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state, strict=True)
    elif not smoke:
        raise ValueError("Standard ResNet runs require a local ImageNet weight file")
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False)
    return backbone.eval().to(device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_memory(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1024**2
    return 0.0


def embed(root, rows, backbone, transform, device, batch_size, jobs):
    encoded = []
    synchronize(device)
    start = perf_counter()

    def load(row):
        return transform(load_rgb(root / row["path"]))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        with torch.inference_mode():
            for start_index in range(0, len(rows), batch_size):
                batch = torch.stack(list(pool.map(load, rows[start_index:start_index + batch_size])))
                encoded.append(backbone(batch.to(device)).cpu())

    synchronize(device)
    return torch.cat(encoded), perf_counter() - start


def run_metrics(head, features, labels):
    with torch.inference_mode():
        logits = head(features)
        loss = float(nn.functional.cross_entropy(logits, labels).item())
        probabilities = logits.softmax(dim=1)
        predicted = logits.argmax(dim=1).cpu().numpy()
        return loss, metrics(labels.cpu().numpy(), predicted), predicted, probabilities.cpu().numpy()


def train_epoch(head, optimizer, features, labels, batch_size, generator):
    head.train()
    order = torch.randperm(len(features), generator=generator)
    cumulative_loss = 0.0
    for batch in order.split(batch_size):
        index = batch.to(features.device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(head(features[index]), labels[index])
        loss.backward()
        optimizer.step()
        cumulative_loss += loss.detach().item() * len(index)
    return cumulative_loss / len(features)


def train_head(result, run_fold, train_x, train_y, valid_x, valid_y, device, epochs, batch_size):
    seed = SEED + run_fold
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = nn.Linear(FEATURE_DIM, len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    stage = "refit" if run_fold == 0 else f"fold_{run_fold}"
    states = []
    total_train_seconds = 0.0

    with SummaryWriter(log_dir=str(result / "tensorboard" / stage), flush_secs=5) as writer:
        for epoch in range(1, epochs + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            synchronize(device)
            start = perf_counter()
            optimization_loss = train_epoch(head, optimizer, train_x, train_y, batch_size, generator)
            synchronize(device)
            train_seconds = perf_counter() - start
            total_train_seconds += train_seconds

            head.eval()
            start = perf_counter()
            train_loss, train_metrics, _, _ = run_metrics(head, train_x, train_y)
            train_metric_seconds = perf_counter() - start

            valid_loss = None
            valid_metrics = {}
            validation_seconds = None
            predicted = scores = None
            if valid_x is not None:
                start = perf_counter()
                valid_loss, valid_metrics, predicted, scores = run_metrics(head, valid_x, valid_y)
                validation_seconds = perf_counter() - start

            row = {
                "stage": stage, "fold": run_fold, "epoch": epoch, "seed": seed, "train_count": len(train_y),
                "validation_count": len(valid_y) if valid_y is not None else 0,
                "optimization_loss": optimization_loss, "train_loss": train_loss,
                "train_accuracy": train_metrics["accuracy"], "train_macro_f1": train_metrics["macro_f1"],
                "validation_loss": valid_loss, "validation_accuracy": valid_metrics.get("accuracy"),
                "validation_macro_f1": valid_metrics.get("macro_f1"), "learning_rate": optimizer.param_groups[0]["lr"],
                "train_seconds": train_seconds, "train_metric_seconds": train_metric_seconds,
                "validation_seconds": validation_seconds, "epoch_seconds": train_seconds + train_metric_seconds + (validation_seconds or 0),
                "gpu_peak_mib": gpu_memory(device),
            }
            append_row(result / "epochs.csv", row)
            for key in ("train_loss", "train_accuracy", "train_macro_f1", "validation_loss", "validation_accuracy",
                        "validation_macro_f1", "learning_rate", "train_seconds", "validation_seconds", "epoch_seconds", "gpu_peak_mib"):
                if row[key] is not None:
                    writer.add_scalar(key, row[key], epoch)
            writer.flush()
            if valid_x is not None:
                states.append((valid_metrics, predicted, scores))

    for index, event in enumerate(sorted((result / "tensorboard" / stage).glob("events.out.tfevents.*")), start=1):
        event.replace(event.with_name(f"events.out.tfevents.flowers.{index:04d}"))
    return head, states, total_train_seconds


def run_resnet(root, run, weights, device_name, jobs, smoke):
    if weights is not None:
        weight_hash = sha256(weights)
        if not weight_hash.startswith("f37072fd"):
            raise ValueError("Expected official ResNet18 IMAGENET1K_V1 weights")
    else:
        weight_hash = None

    if device_name == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if device_name == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expose exactly one CUDA device before running the CUDA stage")
    device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
    torch.set_num_threads(jobs)
    epochs = 2 if smoke else 15
    batch_size = 64
    backbone = load_backbone(weights, device, smoke)
    if backbone.training or any(parameter.requires_grad for parameter in backbone.parameters()):
        raise RuntimeError("ResNet backbone must be frozen in evaluation mode")
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()

    result = run / "resnet"
    result.mkdir(exist_ok=False)
    features = "imagenet_embeddings" if weights else "random_embeddings_smoke"
    configuration = {"adamw_lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_size": batch_size}
    write_json(result / "config.json", {
        "mode": "smoke" if smoke else "standard", "seed": SEED, "device": device_name, "worker_threads": jobs,
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_runtime": torch.version.cuda if device.type == "cuda" else None,
        "max_epochs": epochs, "folds": FOLDS, "backbone_training": backbone.training,
        "trainable_backbone_parameters": sum(p.numel() for p in backbone.parameters() if p.requires_grad),
        "trainable_head_parameters": (FEATURE_DIM + 1) * len(CLASSES),
        "feature_dimension": FEATURE_DIM, "input_transform": str(transform),
        "pretrained": weights is not None, "weights_sha256": weight_hash, "weight_source": WEIGHTS_URL if weights else None,
        "environment": environment(), **configuration,
    })
    print("Extracting frozen ResNet-18 features for the development set", flush=True)
    dev_rows, dev_labels, dev_folds = partition(run, "development")
    embeddings, dev_feature_seconds = embed(root, dev_rows, backbone, transform, device, batch_size, jobs)
    torch.save(embeddings, result / "development_embeddings.pt")
    dev_x = embeddings.to(device)
    dev_y = torch.as_tensor(dev_labels, dtype=torch.long, device=device)
    out_of_fold = []
    for fold in range(1, FOLDS + 1):
        print(f"Training ResNet-18 classification head, fold {fold}/{FOLDS}", flush=True)
        train = torch.as_tensor(np.flatnonzero(dev_folds != fold), device=device)
        valid = torch.as_tensor(np.flatnonzero(dev_folds == fold), device=device)
        _, epoch_states, _ = train_head(result, fold, dev_x[train], dev_y[train], dev_x[valid], dev_y[valid], device, epochs, batch_size)
        out_of_fold.append((np.flatnonzero(dev_folds == fold), epoch_states))

    summaries = []
    for index in range(epochs):
        cv = fold_summary([states[index][0] for _, states in out_of_fold])
        append_row(result / "cv_epoch_summary.csv", {"epoch": index + 1, **cv})
        summaries.append(cv)
    selected = max(range(epochs), key=lambda index: summaries[index]["macro_f1_mean"])
    configuration.update(epochs=selected + 1)
    write_json(result / "selected.json", configuration)

    validation = []
    for indexes, states in out_of_fold:
        _, predicted, scores = states[selected]
        validation.extend(prediction_records(
            "resnet18", "validation", [dev_rows[index] for index in indexes], predicted, scores, "probability",
        ))

    print(f"Refitting the ResNet-18 classification head for {selected + 1} epochs", flush=True)
    head, _, fit_seconds = train_head(result, 0, dev_x, dev_y, None, None, device, selected + 1, batch_size)
    torch.save({"class_names": CLASSES, "head": head.cpu().state_dict(), "epochs": selected + 1}, result / "head.pt")
    head.to(device).eval()

    print("Extracting and evaluating held-out ResNet-18 features", flush=True)
    test_rows, test_labels, _ = partition(run, "test")
    encodings, test_feature_seconds = embed(root, test_rows, backbone, transform, device, batch_size, jobs)
    torch.save(encodings, result / "test_embeddings.pt")
    test_x = encodings.to(device)
    test_y = torch.as_tensor(test_labels, dtype=torch.long, device=device)
    synchronize(device)
    start = perf_counter()
    with torch.inference_mode():
        head(test_x).argmax(dim=1).cpu()
    synchronize(device)
    predict_seconds = perf_counter() - start
    test_loss, test_metrics, predicted, scores = run_metrics(head, test_x, test_y)
    write_json(result / "refit.json", {"test_loss": test_loss, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                                     "train_count": len(dev_labels), "test_count": len(test_labels)})
    test = prediction_records("resnet18", "test", test_rows, predicted, scores, "probability")
    if test_metrics != write_evaluation(result, "resnet18", validation, test):
        raise RuntimeError("Prediction records do not match ResNet metrics")
    append_summary(
        result / "summary.csv", "resnet18", "resnet18_linear_head", features, configuration, summaries[selected], test_metrics,
        {"fit": fit_seconds, "predict": predict_seconds, "dev_features": dev_feature_seconds, "test_features": test_feature_seconds}, device_name,
    )
