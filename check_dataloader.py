from pathlib import Path
import torch
from torch.utils.data import DataLoader

from dataset import LogoDataset, SUPPORTED_TASKS
from transforms import get_basic_transform
from model import MultiHeadResNet18


def main():
    # 測試 task_a 任務
    TASK = "task_a"

    # 這裡配合 train.py 的過渡邏輯
    train_dir = Path("dataset") / TASK / "train"
    if not train_dir.exists() and Path("dataset/train").exists():
        train_dir = Path("dataset/train")

    print(f"Checking task: {TASK}")
    print(f"Data source: {train_dir}")

    transform = get_basic_transform()

    try:
        train_ds = LogoDataset(train_dir, transform=transform, task_name=TASK)
        print(f"Dataset size: {len(train_ds)}")

        if len(train_ds) == 0:
            print("Warning: Dataset is empty!")
            return

        train_loader = DataLoader(
            train_ds,
            batch_size=4,
            shuffle=True,
            num_workers=0,
        )

        # 拿一個 batch 出來看
        images, labels = next(iter(train_loader))
        print("Batch image shape:", images.shape)
        print("Batch labels:", labels)

        # 測試模型前向傳播
        model = MultiHeadResNet18(tasks=SUPPORTED_TASKS, pretrained=False)
        model.eval()
        with torch.no_grad():
            outputs = model(images, task_name=TASK)
            print(f"Model output shape for task '{TASK}':", outputs.shape)

    except Exception as e:
        print(f"Error during check: {e}")


if __name__ == "__main__":
    main()
