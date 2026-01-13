import os
from pathlib import Path
from PIL import Image

import json
from pathlib import Path
from PIL import Image

# ====== 載入設定 ======
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

ACTIVE_TASKS = CONFIG["active_tasks"]
CLASSES = CONFIG["image_processing"]["classes"]
TARGET_SIZE = CONFIG["image_processing"]["target_size"]
PAD_COLOR = (255, 255, 255)  # 白底

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTS


def collect_images(dir_path: Path):
    if not dir_path.exists():
        return []
    return [p for p in dir_path.iterdir() if p.is_file() and is_image_file(p)]


def resize_with_padding(img: Image.Image, target_size: int) -> Image.Image:
    """等比例 resize + padding 成正方形"""
    w, h = img.size
    scale = target_size / max(w, h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    img = img.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), PAD_COLOR)
    left = (target_size - new_w) // 2
    top = (target_size - new_h) // 2

    canvas.paste(img, (left, top))
    return canvas


def process_and_save(src_path: Path, dst_path: Path):
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        img = resize_with_padding(img, TARGET_SIZE)

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path)


def main():
    print(f"=== Batch Prepare Dataset ===")
    print(f"Active Tasks: {ACTIVE_TASKS}")
    print(f"Target size: {TARGET_SIZE}x{TARGET_SIZE}\n")

    for task in ACTIVE_TASKS:
        raw_dir = BASE_DIR / "image_raw" / task
        out_dir = BASE_DIR / "dataset" / task / "all"

        print(f"[{task}] Processing...")
        if not raw_dir.exists():
            print(f"  [Skip] Raw directory {raw_dir} does not exist!")
            continue

        for cls in CLASSES:
            src_dir = raw_dir / cls
            dst_dir = out_dir / cls

            images = collect_images(src_dir)

            if not images:
                print(f"  [Skip] {cls}: no images found")
                continue

            print(f"  {cls}: {len(images)} images")

            for img_path in images:
                out_path = dst_dir / img_path.name
                if out_path.exists():
                    out_path = dst_dir / \
                        f"{img_path.stem}__dup{img_path.suffix}"
                process_and_save(img_path, out_path)

    print(f"\nAll tasks processed.")


if __name__ == "__main__":
    main()
