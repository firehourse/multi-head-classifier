import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import mlflow
import os
import json

from dataset import LogoDataset
from transforms import get_train_transform, get_val_transform
from model import MultiHeadResNet18

import json

# ====== 載入設定 ======
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

ACTIVE_TASKS = CONFIG["active_tasks"]
TASK = CONFIG["current_train_task"]
BATCH_SIZE = CONFIG["training"]["batch_size"]
EPOCHS = CONFIG["training"]["epochs_stage1"]
FINE_TUNE_EPOCHS = CONFIG["training"]["epochs_stage2"]
LR_FC = CONFIG["training"]["lr_fc"]
LR_LAYER4 = CONFIG["training"]["lr_layer4"]
PATIENCE = CONFIG["training"].get("patience", 7)
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
# 儲存包含所有 head 的模型，但檔名標註目前主要訓練的任務
CHECKPOINT_PATH = CHECKPOINT_DIR / f"resnet18_multihead_{TASK}.pt"


# ====== 評估 ======
def evaluate(model, loader, criterion, task_name):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    # recall for logo (label=1)
    tp = 0
    fn = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # 使用指定的 task head
            outputs = model(images, task_name=task_name)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            tp += ((preds == 1) & (labels == 1)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()

    avg_loss = total_loss / total
    acc = correct / total
    recall = tp / (tp + fn + 1e-8)

    return avg_loss, acc, recall


# ====== 主訓練流程 ======
def main():
    print(f"--- Initialization ---")
    print(f"Active Tasks in Model: {ACTIVE_TASKS}")
    print(f"Current Training Task: {TASK}")
    print(f"Device: {DEVICE}")

    # ====== MLflow Setup ======
    mlflow_enabled = True
    try:
        print("Initializing MLflow...")
        mlflow.set_experiment("Logo_Classifier_MultiHead")
    except Exception as e:
        print(f"Warning: MLflow initialization failed: {e}")
        mlflow_enabled = False

    # 執行訓練
    if mlflow_enabled:
        try:
            with mlflow.start_run(run_name=f"Train_{TASK}"):
                mlflow.log_params({
                    "active_tasks": str(ACTIVE_TASKS),
                    "task": TASK,
                    "batch_size": BATCH_SIZE,
                    "epochs_stage1": EPOCHS,
                    "epochs_stage2": FINE_TUNE_EPOCHS,
                    "lr_fc": LR_FC,
                    "lr_layer4": LR_LAYER4,
                    "device": DEVICE
                })
                do_train(mlflow_enabled=True)
        except Exception as e:
            print(
                f"MLflow Run Error: {e}, falling back to non-mlflow training.")
            do_train(mlflow_enabled=False)
    else:
        do_train(mlflow_enabled=False)


def do_train(mlflow_enabled=False):
    # ====== Dataset ======
    print("Setting up datasets...")
    train_parent = Path("dataset") / TASK / "train"
    val_parent = Path("dataset") / TASK / "val"

    train_ds = LogoDataset(train_parent, task_name=TASK,
                           transform=get_train_transform())
    val_ds = LogoDataset(val_parent, task_name=TASK,
                         transform=get_val_transform())

    print(f"Dataset Size: Train={len(train_ds)}, Val={len(val_ds)}")

    if len(train_ds) == 0:
        print(f"Error: No training data for task '{TASK}' in {train_parent}")
        return

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ====== Model ======
    print("Building model...")
    model = MultiHeadResNet18(tasks=ACTIVE_TASKS, pretrained=True)

    if CHECKPOINT_PATH.exists():
        print(f"Loading existing checkpoint: {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        print("Checking for other task checkpoints...")
        possible_ckpts = list(CHECKPOINT_DIR.glob("resnet18_multihead_*.pt"))
        if possible_ckpts:
            latest_ckpt = max(possible_ckpts, key=lambda p: p.stat().st_mtime)
            print(f"Loading backbone from: {latest_ckpt}")
            ckpt = torch.load(latest_ckpt, map_location=DEVICE)
            state_dict = ckpt["model_state_dict"] if isinstance(
                ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict, strict=False)
        else:
            print("No existing checkpoints found. Starting from scratch.")

    # ====== Stage 1: Train Head Only ======
    print(f"\n--- Stage 1: Train {TASK} head only ---")
    for param in model.resnet.parameters():
        param.requires_grad = False
    for param in model.heads.parameters():
        param.requires_grad = False
    current_head = model.get_head(TASK)
    for param in current_head.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(current_head.parameters(), lr=LR_FC)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images, task_name=TASK)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        val_loss, val_acc, val_recall = evaluate(
            model, val_loader, criterion, TASK)
        train_loss = running_loss / len(train_ds)

        # Update Scheduler
        scheduler.step(val_loss)

        # Log Metrics to MLflow
        if mlflow_enabled:
            mlflow.log_metrics({
                "stage1_train_loss": train_loss,
                "stage1_val_loss": val_loss,
                "stage1_val_acc": val_acc,
                "stage1_val_recall": val_recall,
                "stage1_lr": optimizer.param_groups[0]['lr']
            }, step=epoch)

        print(
            f"[Epoch {epoch:02d}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.3f} | lr={optimizer.param_groups[0]['lr']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"Saving best model (Stage 1)...")
            torch.save({"model_state_dict": model.state_dict(),
                       "task": TASK, "active_tasks": ACTIVE_TASKS}, CHECKPOINT_PATH)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered in Stage 1 at epoch {epoch}")
                break

    # ====== Stage 2: Fine-tune backbone layer4 + head ======
    print(f"\n--- Stage 2: Fine-tune backbone layer4 + {TASK} head ---")
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.resnet.named_parameters():
        if name.startswith("layer4"):
            param.requires_grad = True
    for param in current_head.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam([
        {"params": model.resnet.layer4.parameters(), "lr": LR_LAYER4},
        {"params": current_head.parameters(), "lr": LR_FC},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    patience_counter = 0
    for epoch in range(1, FINE_TUNE_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images, task_name=TASK)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        val_loss, val_acc, val_recall = evaluate(
            model, val_loader, criterion, TASK)

        # Update Scheduler
        scheduler.step(val_loss)

        # Log Metrics to MLflow
        if mlflow_enabled:
            mlflow.log_metrics({
                "stage2_val_loss": val_loss,
                "stage2_val_acc": val_acc,
                "stage2_val_recall": val_recall,
                "stage2_lr": optimizer.param_groups[0]['lr']
            }, step=epoch)

        print(
            f"[FT Epoch {epoch:02d}] val_loss={val_loss:.4f} | val_acc={val_acc:.3f} | lr={optimizer.param_groups[0]['lr']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"Saving best model (Stage 2)...")
            torch.save({"model_state_dict": model.state_dict(),
                       "task": TASK, "active_tasks": ACTIVE_TASKS}, CHECKPOINT_PATH)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered in Stage 2 at epoch {epoch}")
                break

    # Log Final Model Artifact
    if mlflow_enabled:
        try:
            mlflow.log_artifact(str(CHECKPOINT_PATH))
        except:
            pass

    print(f"\nTraining finished. Best model saved at {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
