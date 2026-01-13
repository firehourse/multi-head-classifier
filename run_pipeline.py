import json
import os
import subprocess
import shutil
from pathlib import Path

# ================= 設定 =================
CONFIG_FILE = "config.json"
CHECKPOINT_DIR = Path("checkpoints")
DATASET_DIR = Path("dataset")


def run_command(cmd):
    print(f"执行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"❌ 命令执行失败: {cmd}")
        return False
    return True


def update_config_task(task_name):
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["current_train_task"] = task_name
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)


def main():
    print("=== 🚀 全自動多頭模型流水線啟動 ===")

    # 1. 清理環境 (依照需求分開清理)
    print("\n[Step 1] 清理舊資料與模型...")
    # 分開執行兩隻清理腳本，方便未來手動控制
    if not run_command(["python", "cleanup_checkpoints.py"]):
        return
    if not run_command(["python", "cleanup_dataset.py"]):
        return

    # 2. 載入配置
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)
    tasks = config["active_tasks"]

    # 3. 處理資料
    print("\n[Step 2] 資料預處理 (Prepare & Split)...")
    if not run_command(["uv", "run", "prepare_dataset.py"]):
        return
    if not run_command(["uv", "run", "split_dataset.py"]):
        return

    # 4. 循環訓練
    print("\n[Step 3] 開始循環增量訓練...")
    for idx, task in enumerate(tasks):
        print(f"\n--- 正在訓練任務 {idx+1}/{len(tasks)}: {task} ---")
        update_config_task(task)
        if not run_command(["uv", "run", "train.py"]):
            print(f"❌ 任務 {task} 訓練中斷")
            return

    # 5. 匯出 ONNX
    print("\n[Step 4] 匯出通用 ONNX 模型...")
    # 確保匯出腳本載入的是最後一個任務的 checkpoint
    update_config_task(tasks[-1])
    if not run_command(["uv", "run", "export_onnx.py"]):
        return

    # 6. 最後掃描
    print("\n[Step 5] 執行全目錄預測掃描...")
    if not run_command(["uv", "run", "batch_infer.py"]):
        return

    print("\n✅ 全流程完成！")
    print(f"最終模型已產出: {CHECKPOINT_DIR / 'resnet18_universal.onnx'}")
    print(f"詳細報告請見: external_scan_report.txt")


if __name__ == "__main__":
    main()
