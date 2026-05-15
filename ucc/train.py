from ultralytics import YOLO
import os
import sys
import argparse
# 這個腳本用於訓練 YOLO 模型，並允許通過命令行參數指定權重文件和數據集配置文件。
# 使用範例:
#    python train.py --epochs 50 --batch 16

def main():
    # 設定參數解析器
    parser = argparse.ArgumentParser(description='YOLO Training Script')
    parser.add_argument('--weights', type=str, default="./yolo12n.pt", help='Path to weights file')
    parser.add_argument('--data', type=str, default="dataset.yaml", help='Path to dataset.yaml')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--imgsz', type=int, default=544, help='Image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    args = parser.parse_args()
    weights = args.weights
    data_yaml = args.data

    print(f"Starting training with:")
    print(f"- Weights: {weights}")
    print(f"- Data: {data_yaml}")
    print(f"- Epochs: {args.epochs}")
    print(f"- ImgSize: {args.imgsz}")
    print(f"- Batch: {args.batch}")

    if not os.path.exists(weights):
        # 這裡保留原本邏輯，報錯
        print(f"Error: weights file not found: {weights}")
        sys.exit(1) # 可選擇是否強制退出，或讓 ultralytics 自動處理

    if not os.path.exists(data_yaml):
        print(f"Error: data config not found: {data_yaml}")
        sys.exit(1)

    try:
        model = YOLO(weights)
    except Exception as e:
        print("Failed to load YOLO model:", e)
        sys.exit(1)

    # Train
    results = model.train(data=data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    
if __name__ == "__main__":
    main()

