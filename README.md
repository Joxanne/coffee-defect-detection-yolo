# Coffee Defect Detection — YOLOv12

UCC Taiwan 咖啡生產線異物（瑕疵）偵測系統，使用 YOLOv12n 模型進行目標偵測。

---

## Problem Statement

在咖啡豆生產線上，異物混入（石頭、木屑、劣質豆）是品管關鍵挑戰。本專案針對 UCC Taiwan 的產線影像，訓練 YOLO 模型自動偵測瑕疵目標，取代人工目視檢查，提升效率與一致性。

---

## Dataset

| 項目 | 內容 |
|------|------|
| 來源 | UCC Taiwan 生產線拍攝影像（私有資料集） |
| 類別數 | 1（anomaly） |
| 訓練集 | 80 張 |
| 驗證集 | 10 張 |
| 測試集 | 10 張 |
| 標註格式 | YOLO（xywhn .txt） |

> 資料集為企業私有，不包含於本 repo（`dataset/images/` 已 .gitignore）。

---

## Model & Training

```
基礎模型：YOLOv12n（YOLO12 Nano）
預訓練權重：ImageNet
```

| 設定 | 值 |
|------|-----|
| Epochs | 50 |
| Batch Size | 16 |
| Image Size | 544 × 544 |
| Optimizer | Auto（AdamW） |
| Augmentation | Mosaic, HSV, Flip, RandAugment |
| NMS IoU 閾值 | 0.7 |

---

## Results

| 指標 | 數值 |
|------|------|
| mAP50 | **98.8%** |
| Precision | 95.1% |
| Recall | 95.7% |
| mAP50-95 | 50.4% |

### 訓練曲線

![訓練曲線](images/01_training_results.png)

### Precision-Recall 曲線

![PR 曲線](images/03_pr_curve.png)

### Confusion Matrix（驗證集）

![Confusion Matrix（驗證集）](images/02_confusion_matrix_normalized.png)

### Confusion Matrix（測試集）

![Confusion Matrix（測試集）](images/04_test_confusion_matrix.png)

---

## Pipeline Architecture

```
Input Image
    ↓
YOLOv12n Backbone（Feature Extraction）
    ↓
Detection Head（Bounding Box + Confidence）
    ↓
NMS（IoU = 0.7）
    ↓
Anomaly Bounding Box Output
```

---

## 專案結構

```
coffee-defect-detection-yolo/
├── images/                          # README 圖片（訓練結果）
└── ucc/
    ├── train.py                     # 訓練腳本（支援 argparse）
    ├── test.py                      # 測試腳本（混淆矩陣 + 比較圖輸出）
    ├── dataset.yaml                 # 資料集設定
    ├── requirements.txt             # 套件需求
    ├── runs/detect/train/           # 訓練結果（Loss 曲線、PR 曲線、混淆矩陣）
    └── test_result/                 # 測試結果（confusion_matrix.png）
```

---

## 環境需求

```bash
pip install -r ucc/requirements.txt
```

| 套件 | 用途 |
|------|------|
| ultralytics | YOLOv12 訓練與推論 |
| opencv-python | 影像讀寫與視覺化 |
| matplotlib / seaborn | 混淆矩陣繪製 |
| pyyaml | 資料集設定解析 |
| Pillow | 影像大小讀取 |

---

## 執行方式

```bash
cd ucc

# 訓練
python train.py --epochs 50 --batch 16 --imgsz 544

# 測試（產生混淆矩陣與預測比對圖）
python test.py --weights runs/detect/train/weights/best.pt --data dataset.yaml
```
