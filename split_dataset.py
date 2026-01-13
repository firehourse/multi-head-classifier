import os
import random
import shutil
from pathlib import Path

import json
from pathlib import Path
import random
import shutil

# ====== 載入設定 ======
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

ACTIVE_TASKS = CONFIG["active_tasks"]
CLASSES = CONFIG["image_processing"]["classes"]
VAL_RATIO = 0.2
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def get_image_files(dir_path: Path):
    if not dir_path.exists():
        return []
    return [p for p in dir_path.iterdir() if p.is_file() and is_image_file(p)]


def process_split(task):
    task_dir = BASE_DIR / "dataset" / task
    all_dir = task_dir / "all"
    train_dir = task_dir / "train"
    val_dir = task_dir / "val"

    print(f"[{task}] Splitting dataset/all → train / val...")

    if not all_dir.exists():
        print(f"  [Skip] 'all' directory not found.")
        return

    for cls in CLASSES:
        src_cls_dir = all_dir / cls
        train_cls_dir = train_dir / cls
        val_cls_dir = val_dir / cls

        train_cls_dir.mkdir(parents=True, exist_ok=True)
        val_cls_dir.mkdir(parents=True, exist_ok=True)

        images = get_image_files(src_cls_dir)
        total = len(images)

        if total == 0:
            continue

        val_count = max(1, int(total * VAL_RATIO))
        random.shuffle(images)

        val_images = images[:val_count]
        train_images = images[val_count:]

        print(
            f"  {cls}: total={total}, train={len(train_images)}, val={len(val_images)}")

        for img in val_images:
            shutil.move(str(img), str(val_cls_dir / img.name))
        for img in train_images:
            shutil.move(str(img), str(train_cls_dir / img.name))


def main():
    print(f"=== Batch Split Dataset ===")
    print(f"Active Tasks: {ACTIVE_TASKS}\n")

    for task in ACTIVE_TASKS:
        process_split(task)

    print(f"\nAll tasks split finished.")


if __name__ == "__main__":
    main()
