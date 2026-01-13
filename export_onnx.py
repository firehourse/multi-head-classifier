from pathlib import Path
import torch
import torch.nn as nn
from model import MultiHeadResNet18
from train import ACTIVE_TASKS

# 指定我們要載入的 checkpoint (最後練完的那個)
TASK = "task_b"
CHECKPOINT_PATH = Path(f"checkpoints/resnet18_multihead_{TASK}.pt")
ONNX_PATH = Path("checkpoints/resnet18_universal.onnx")
DEVICE = "cpu"


def build_model():
    # 根據目前的 ACTIVE_TASKS 建立模型
    model = MultiHeadResNet18(tasks=ACTIVE_TASKS, pretrained=False)
    return model


# ===== load model =====
if not CHECKPOINT_PATH.exists():
    print(f"Error: Checkpoint {CHECKPOINT_PATH} not found!")
    exit(1)

print(f"Loading checkpoint from: {CHECKPOINT_PATH}")
ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model = build_model()

# 載入權重 (使用 strict=False)
model.load_state_dict(ckpt["model_state_dict"], strict=False)
model.eval()

# ===== 準備 Dummy Input =====
dummy_img = torch.randn(1, 3, 224, 224)
dummy_task = torch.tensor([0], dtype=torch.long)

# ===== export =====
torch.onnx.export(
    model,
    (dummy_img, None, dummy_task),
    ONNX_PATH,
    input_names=["image", "task_index"],
    output_names=["logits"],
    dynamic_axes={
        "image": {0: "batch_size"},
        "task_index": {0: "batch_size"},
        "logits": {0: "batch_size"},
    },
    opset_version=15,
)

print(f"\nExported Universal Multi-head ONNX model to: {ONNX_PATH}")
print(f"Active Tasks during export: {ACTIVE_TASKS}")
print(f"Task Mapping (task_index):")
for i, task in enumerate(ACTIVE_TASKS):
    print(f"  {i}: {task}")
