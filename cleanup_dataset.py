import shutil
from pathlib import Path


def cleanup():
    dataset_dir = Path("dataset")
    print(f"🧹 正在清理資料集目錄: {dataset_dir.absolute()}")

    if dataset_dir.exists():
        # 刪除整個目錄
        shutil.rmtree(dataset_dir)
        # 重新建立空的根目錄
        dataset_dir.mkdir()
        print("✅ 已清空 dataset 資料夾。")
    else:
        dataset_dir.mkdir()
        print("ℹ️ dataset 資料夾本就不存在，已建立空目錄。")


if __name__ == "__main__":
    cleanup()
