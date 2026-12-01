"""Compare the handcrafted-feature Random Forest with the Deep_Learning ResNet-50.

Run from the project root:
    python compare_models.py --dataset-dir C:/path/to/cassava-dataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

from Deep_Learning.data import build_dataloaders
from Deep_Learning.evaluation import compute_metrics
from Deep_Learning.losses import build_loss
from Deep_Learning.models import build_resnet, param_groups, set_backbone_trainable
from Deep_Learning.training import evaluate, seed_everything, train_one_epoch, warmup_cosine


ROOT = Path(__file__).resolve().parent
SEED = 42
NUM_CLASSES = 5
BACKBONE_LR_MULT = 0.1
WARMUP_EPOCHS = 1.0
FREEZE_EPOCHS = 1


def extract_features(image: np.ndarray) -> np.ndarray:
    """Create the 962 handcrafted color, spatial, edge, and texture features."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    features = []

    for channel in range(3):
        bounds = (0, 180) if channel == 0 else (0, 256)
        hist = cv2.calcHist([hsv], [channel], None, [256], bounds)
        features.extend(cv2.normalize(hist, hist).flatten())

    for channel in range(3):
        hist = cv2.calcHist([lab], [channel], None, [32], [0, 256])
        features.extend(cv2.normalize(hist, hist).flatten())

    h_step, w_step = hsv.shape[0] // 4, hsv.shape[1] // 4
    for row in range(4):
        for col in range(4):
            patch = hsv[row * h_step:(row + 1) * h_step,
                        col * w_step:(col + 1) * w_step]
            features.extend(patch.mean(axis=(0, 1)))
            features.extend(patch.std(axis=(0, 1)))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    features.extend((np.mean(edges > 0), cv2.Laplacian(gray, cv2.CV_64F).var()))
    return np.asarray(features, dtype=np.float32)


def find_dataset_dir(explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend((
        ROOT / "dataset",
        ROOT,
        Path.home() / "Downloads" / "cassava-leaf-disease-classification",
    ))
    for candidate in candidates:
        if (candidate / "train.csv").is_file():
            return candidate
    raise FileNotFoundError("Could not find train.csv. Pass --dataset-dir explicitly.")


def rf_features(frame: pd.DataFrame, image_dir: Path, image_size: int):
    features = []
    labels = []
    for _, row in frame.iterrows():
        image_path = image_dir / row["image_id"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read dataset image: {image_path}")
        image = cv2.resize(image, (image_size, image_size))
        features.append(extract_features(image))
        labels.append(int(row["label"]))
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def metrics_report(name: str, labels: np.ndarray, predictions: np.ndarray,
                   target_names: list[str]):
    metrics = compute_metrics(labels, predictions)
    return {
        "model": name,
        "accuracy": float(metrics["acc"]),
        "balanced_accuracy": float(metrics["balanced_acc"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "classification_report": classification_report(
            labels, predictions, target_names=target_names,
            digits=4, zero_division=0,
        ),
    }


def train_resnet(data, args, device: torch.device, output_dir: Path):
    model = build_resnet(
        "resnet50",
        num_classes=NUM_CLASSES,
        pretrained=True,
        dropout=args.dropout,
        freeze_backbone=FREEZE_EPOCHS > 0,
    ).to(device)
    optimizer = torch.optim.AdamW(
        param_groups(model, args.learning_rate, BACKBONE_LR_MULT, args.weight_decay)
    )
    criterion = build_loss(
        args.loss, data.loss_weights, args.label_smoothing, args.focal_gamma
    ).to(device)
    eval_criterion = torch.nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    steps = len(data.train)
    scheduler = warmup_cosine(
        optimizer,
        int(WARMUP_EPOCHS * steps),
        args.epochs * steps,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        if epoch == FREEZE_EPOCHS + 1 and FREEZE_EPOCHS > 0:
            set_backbone_trainable(model, True)
            print("[resnet-50] backbone unfrozen")

        train_loss = train_one_epoch(
            model, data.train, criterion, optimizer, scheduler, scaler,
            device, use_amp,
        )
        val_metrics, _, _, _ = evaluate(
            model, data.val, eval_criterion, device, use_amp
        )
        macro_f1 = val_metrics["macro_f1"]
        print(
            f"[resnet-50] epoch {epoch:02d} "
            f"train_loss={train_loss:.4f} val_macro_f1={macro_f1:.4f}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            torch.save(best_state, output_dir / "resnet50_best.pt")
        elif epoch - best_epoch >= args.patience:
            print("[resnet-50] early stopping")
            break

    if best_state is None:
        raise RuntimeError("ResNet training did not produce a validation checkpoint")

    model.load_state_dict(best_state)
    test_metrics, labels, predictions, probabilities = evaluate(
        model, data.test, eval_criterion, device, use_amp
    )
    np.save(output_dir / "resnet50_test_predictions.npy", predictions)
    np.save(output_dir / "resnet50_test_probabilities.npy", probabilities)
    return labels, predictions, best_epoch, best_f1, test_metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["grouped", "random", "stratified"], default="grouped")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--rf-image-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--loss", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--resnet-imbalance",
        choices=["none", "sampler", "weights", "oversample"],
        default="sampler",
    )
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--oversample-target", default="median")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "comparison_results")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.oversample_target.isdigit():
        args.oversample_target = int(args.oversample_target)
    seed_everything(SEED)
    print("[device] checking available accelerators...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    dataset_dir = find_dataset_dir(args.dataset_dir)
    image_dir = dataset_dir / "train_images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    target_names = [f"Class {label}" for label in range(NUM_CLASSES)]
    mapping_file = dataset_dir / "label_num_to_disease_map.json"
    if mapping_file.is_file():
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        target_names = [mapping[str(label)] for label in range(NUM_CLASSES)]

    split_file = ROOT / "splits" / "splits.csv"
    data = build_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fold=args.val_fold,
        imbalance=args.resnet_imbalance,
        weight_power=args.weight_power,
        oversample_target=args.oversample_target,
        seed=SEED,
        split=args.split,
        split_seed=SEED,
        splits_csv=split_file,
        train_csv=dataset_dir / "train.csv",
        image_dir=image_dir,
        class_names=target_names,
    )
    train_df, val_df, test_df = data.frames
    print(f"[data] train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # RF and ResNet use the same underlying split; no RF-specific downsampling is applied.
    rf_train_x, rf_train_y = rf_features(train_df, image_dir, args.rf_image_size)
    rf_test_x, rf_test_y = rf_features(test_df, image_dir, args.rf_image_size)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    rf.fit(rf_train_x, rf_train_y)
    rf_predictions = rf.predict(rf_test_x)
    np.save(args.output_dir / "random_forest_test_predictions.npy", rf_predictions)

    rf_report = metrics_report(
        "Random Forest (handcrafted features)", rf_test_y, rf_predictions, target_names
    )

    resnet_labels, resnet_predictions, best_epoch, best_val_f1, resnet_test_metrics = (
        train_resnet(data, args, device, args.output_dir)
    )
    if not np.array_equal(rf_test_y, resnet_labels):
        raise RuntimeError("Random Forest and ResNet test labels/order do not match")
    resnet_report = metrics_report(
        "ResNet-50", resnet_labels, resnet_predictions, target_names
    )
    resnet_report["best_epoch"] = best_epoch
    resnet_report["validation_macro_f1"] = best_val_f1
    resnet_report["test_macro_f1_from_dl_evaluator"] = float(
        resnet_test_metrics["macro_f1"]
    )

    result = {
        "dataset_dir": str(dataset_dir),
        "split": args.split,
        "val_fold": args.val_fold,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "random_forest": rf_report,
        "resnet50": resnet_report,
    }
    (args.output_dir / "comparison_test_metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\n=== Random Forest test evaluation ===")
    print(rf_report["classification_report"])
    print("\n=== ResNet-50 test evaluation ===")
    print(resnet_report["classification_report"])
    print(f"\nResults written to: {args.output_dir}")


if __name__ == "__main__":
    main()
