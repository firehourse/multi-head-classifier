import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

# 類別對應
CLASS_TO_LABEL = {
    "no_logo": 0,
    "logo": 1,
}


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class LogoDataset(Dataset):
    def __init__(self, root_dir: Path, transform=None, task_name: str = "task_a"):
        """
        root_dir: 資料路徑 (例如 dataset/task_a/train)
        transform: 影像轉換
        task_name: 任務名稱
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.task_name = task_name
        self.samples = []

        if not self.root_dir.exists():
            print(f"[Warning] Directory {self.root_dir} does not exist.")
            return

        for class_name, label in CLASS_TO_LABEL.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue

            for p in class_dir.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((p, label))

        if len(self.samples) == 0:
            print(
                f"[Warning] No images found for task '{task_name}' in {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # 讀圖 + 強制 RGB
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label
