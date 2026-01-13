import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms
from pathlib import Path
import json

# ================= 設定 =================
THRESHOLD = 0.5
EXTERNAL_IMG_DIR = Path("external_images")
REPORT_FILE = Path("external_scan_report.txt")

# 載入設定
BASE_DIR = Path(__file__).parent
with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

ACTIVE_TASKS = CONFIG["active_tasks"]
TASK_MAP = {name: i for i, name in enumerate(ACTIVE_TASKS)}

# 載入 ONNX
ONNX_PATH = "checkpoints/resnet18_universal.onnx"
SESSION = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

# 影像預處理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def get_probs(img_path, task_idx_val):
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).numpy()
    task_idx = np.array([task_idx_val], dtype=np.int64)
    logits = SESSION.run(None, {"image": x, "task_index": task_idx})[0]
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs[0, 1]


def main():
    print(f"🚀 Starting full sweep of {EXTERNAL_IMG_DIR}...")

    image_files = []
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        image_files.extend(list(EXTERNAL_IMG_DIR.glob(f"*{ext}")))
        image_files.extend(list(EXTERNAL_IMG_DIR.glob(f"*{ext.upper()}")))

    results = []

    header = f"{'File Name':<35} | {'Task A':<10} | {'Task B':<10} | {'Conclusion'}"
    results.append(header)
    results.append("-" * 80)

    for img_path in image_files:
        # 獲取各頭分數
        score_a = get_probs(img_path, 0)  # Index 0: task_a
        score_b = get_probs(img_path, 1)  # Index 1: task_b

        # 邏輯判定
        is_a = score_a > THRESHOLD
        is_b = score_b > THRESHOLD

        if is_a and is_b:
            conclusion = "Both A and B"
        elif is_a:
            conclusion = "Task A Only"
        elif is_b:
            conclusion = "Task B Only"
        else:
            conclusion = "Neither"

        line = f"{img_path.name:<35} | {score_a:>9.4f} | {score_b:>9.4f} | {conclusion}"
        results.append(line)
        print(f"Processed: {img_path.name}")

    # 寫入檔案
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print(f"\n✅ Scan complete. Report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
