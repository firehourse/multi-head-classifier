import shutil
from pathlib import Path


def cleanup():
    checkpoint_dir = Path("checkpoints")
    print(f"🧹 正在清理模型權重目錄: {checkpoint_dir.absolute()}")

    if checkpoint_dir.exists():
        # 刪除整個目錄
        shutil.rmtree(checkpoint_dir)
        # 重新建立空的根目錄
        checkpoint_dir.mkdir()
        print("✅ 已清空 checkpoints 資料夾。")
    else:
        checkpoint_dir.mkdir()
        print("ℹ️ checkpoints 資料夾本就不存在，已建立空目錄。")


if __name__ == "__main__":
    cleanup()
