import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms

from train import ACTIVE_TASKS

# 使用新的通用模型
ONNX_PATH = "checkpoints/resnet18_universal.onnx"
SESSION = ort.InferenceSession(
    ONNX_PATH,
    providers=["CPUExecutionProvider"],
)

# 影像預處理 (需與訓練時一致)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# 動態從目前模型設定建立任務映射
TASK_MAP = {name: i for i, name in enumerate(ACTIVE_TASKS)}


def infer_image(path, task_name="task_a"):
    """
    path: 影像路徑
    task_name: 要執行的任務 (task_a, task_b)
    """
    if task_name not in TASK_MAP:
        raise ValueError(f"Unknown task: {task_name}")

    task_idx = np.array([TASK_MAP[task_name]], dtype=np.int64)

    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0).numpy()

    # 此模型接收兩個輸入: "image" 和 "task_index"
    logits = SESSION.run(None, {
        "image": x,
        "task_index": task_idx
    })[0]

    # Softmax
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    # 返回 label=1 (logo/是) 的機率
    return probs[0, 1]


if __name__ == "__main__":
    # 測試程式
    import sys
    test_img = "external_images/block2.jpeg"  # 請確保路徑正確
    try:
        score = infer_image(test_img, task_name="task_a")
        print(f"Task: task_a | Is Logo Probability: {score:.4f}")
    except Exception as e:
        print(f"Test error: {e}")
