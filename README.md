# Multi-Head Image Classifier (Multi-Head API)

基於 ResNet18 的「可插拔」多頭分類架構。支援多個分類任務共享同一個 Backbone，並透過 `config.json` 進行動態組合。

## 🌟 核心特性
- **唯一真理來源**：所有任務與訓練參數統一由 `config.json` 管理。
- **一鍵式流水線**：提供 `run_pipeline.py` 自動完成清理、處理、訓練、匯出與報告。
- **可插拔頭 (Pluggable Heads)**：隨時在 `active_tasks` 中增減任務，模型自動調整結構。
- **增量繼承**：新任務訓練時會自動載入既有 Checkpoint，繼承舊有 Backbone 經驗與其他 Head 權重。

---

## 🛠️ 快速開始 (One-Click)

1.  **環境安裝**
    ```bash
    uv sync
    ```

2.  **資料放入**
    將原始圖片依照分類存放在以下路徑：
    - `image_raw/{task_name}/logo/`
    - `image_raw/{task_name}/no_logo/`

3.  **調整配置 (`config.json`)**
    ```json
    {
        "active_tasks": ["task_a", "task_b"],
        "current_train_task": "task_a",
        "training": { "batch_size": 16, "epochs_stage1": 10, ... }
    }
    ```

4.  **啟動全自動流程**
    ```bash
    uv run python run_pipeline.py
    ```
    *此命令會自動執行：環境清理 -> 資料處理 -> 順序訓練 -> ONNX 匯出 -> 外部圖檔全掃描。*

---

## 📂 腳本說明

### ⚙️ 配置與清理
- `config.json`: 全專案核心設定（任務清單、參數）。
- `cleanup_dataset.py`: 專門清理資料集目錄 (`dataset/`)。
- `cleanup_checkpoints.py`: 專門清理模型權重目錄 (`checkpoints/`)。


### 📊 資料處理
- `prepare_dataset.py`: 批次讀取 `image_raw`，進行 224x224 Resize 與 Padding。
- `split_dataset.py`: 批次將處理後的圖檔切分為 Train (80%) 與 Val (20%)。

### 🏋️ 訓練與匯出
- `train.py`: 核心訓練邏輯。支援兩階段訓練（Head Only -> Fine-tune Layer4）。
- `export_onnx.py`: 匯出支援多頭動態索引的通用 ONNX 模型。

### 🔍 推理與驗證
- `batch_infer.py`: 遍歷 `external_images` 資料夾，產出分類報告 (`external_scan_report.txt`)。
- `infer_onnx.py`: 單張圖片的 ONNX 推理測試。

---

## 📈 技術規格
- **Backbone**: ResNet18
- **Input**: `image` (3x224x224), `task_index` (int64)
- **Output**: `logits` [1, 2]
- **Task Mapping**: 索引順序由 `active_tasks` 列表決定。
  - *範例：`["A", "B"]` -> 0 為 A, 1 為 B。*
- **權重載入**: 採用 `strict=False`，支援在不更動既有權重的狀況下動態增減 Head。
