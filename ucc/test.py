#!/usr/bin/env python3
"""
Run YOLO predict over test images and compute a confusion matrix.

Usage:
    python test.py --w runs\detect\train\weights\best.pt --data dataset.yaml  --out_dir results

Outputs:
 - Confusion matrix saved as results/confusion_matrix.png
 - test images comparison with GT (green) and predictions (red/blue) in results/comparison/
 - yolo predictions for test images saved in results/predictions/
Notes:
 - This script uses IoU >= 0.5 to match detections to ground-truth boxes.
 - Requires `ultralytics`, `pyyaml`, and `Pillow` (for image sizes).
"""
import argparse
import os
import sys
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

try:
    import yaml
except Exception:
    yaml = None

try:
    from PIL import Image
except Exception:
    Image = None

try:
    from ultralytics import YOLO
except Exception as e:
    print("Error: failed to import ultralytics. Install via `pip install ultralytics`.")
    raise

import csv
import math
import numpy as np


def compute_overall_precision_recall(cm: np.ndarray, nc: int, bg_idx: int):
        """Compute overall (micro) precision and recall for the test set.

        cm: confusion matrix with rows = predicted classes, columns = truth.
        nc: number of foreground classes (excluding background)
        bg_idx: background class index (should be nc)

        Returns:
            (precision, recall) as floats.
        """
        # True positives per class are diagonal entries for foreground classes
        tp = np.diag(cm)[:nc]

        # False positives per class: row sum (all truths incl. background) minus TP
        row_sums = cm[:nc, :].sum(axis=1)
        fp = row_sums - tp

        # False negatives per class: column sum (all predictions incl. background) minus TP
        col_sums = cm[:, :nc].sum(axis=0)
        fn = col_sums - tp

        TP_total = tp.sum()
        FP_total = fp.sum()
        FN_total = fn.sum()

        precision = float(TP_total / (TP_total + FP_total)) if (TP_total + FP_total) > 0 else 0.0
        recall = float(TP_total / (TP_total + FN_total)) if (TP_total + FN_total) > 0 else 0.0

        return precision, recall


def xywhn_to_xyxy(x, y, w, h, img_w, img_h):
    cx = x * img_w
    cy = y * img_h
    bw = w * img_w
    bh = h * img_h
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0
    return [x1, y1, x2, y2]


def iou_xyxy(a, b):
    # a and b are [x1,y1,x2,y2]
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    inter = w * h
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def read_data_yaml(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if yaml is None:
        raise RuntimeError("pyyaml not installed (pip install pyyaml)")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def find_test_images(data_cfg, data_dir):
    test_path = data_cfg.get('test')
    if not test_path:
        raise ValueError("no 'test' key in data yaml")
    # If test_path is a file (txt with image list), read it; if directory, list images
    if os.path.isfile(test_path):
        imgs = []
        with open(test_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    imgs.append(line)
        return imgs
    elif os.path.isdir(test_path):
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        imgs = [os.path.join(test_path, p) for p in os.listdir(test_path) if os.path.splitext(p)[1].lower() in exts]
        imgs.sort()
        return imgs
    else:
        # maybe a relative path which doesn't exist currently; try under dataset/images/test
        alt = os.path.join(data_dir, 'images', 'test')
        if os.path.isdir(alt):
            return find_test_images({'test': alt})
        raise FileNotFoundError(f"test path not found: {test_path}")


def label_for_image(img_path, data_cfg, data_dir):
    # Find the label file for a given image. Strategy:
    # - If data_cfg has 'path' or common structure, try to replace 'images' with 'labels'
    base = os.path.splitext(os.path.basename(img_path))[0]
    # try common sibling labels directory
    possible = []
    # same dir with .txt
    possible.append(os.path.join(os.path.dirname(img_path), base + '.txt'))
    # replace images -> labels
    possible.append(img_path.replace(os.path.join('images', ''), os.path.join('labels', '')) + '.txt')
    # dataset/labels/test/<name>.txt
    possible.append(os.path.join(data_dir, 'labels', 'test', base + '.txt'))
    # dataset/labels/<name>.txt
    possible.append(os.path.join(data_dir, 'labels', base + '.txt'))

    for p in possible:
        if os.path.exists(p):
            return p
    # not found -> return None
    return None



def parse_label_file(label_path, img_w, img_h):
    gts = []
    if label_path is None or not os.path.exists(label_path):
        return gts
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            x = float(parts[1]); y = float(parts[2]); w = float(parts[3]); h = float(parts[4])
            xyxy = xywhn_to_xyxy(x, y, w, h, img_w, img_h)
            gts.append((cls, xyxy))
    return gts


def draw_preds_and_gts(img_path, preds, gts, class_names, out_dir='results/comparison'):
    """Draw ground-truth boxes (green) and predicted boxes (red) onto the image and save it.

    preds: list of (class_idx, [x1,y1,x2,y2]) in pixel coords
    gts:   list of (class_idx, [x1,y1,x2,y2]) in pixel coords
    class_names: list of class names
    """
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(img_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    thickness = max(1, int(round(min(w, h) / 500)))
    font_scale = max(0.4, min(w, h) / 1000)

    # Draw GT boxes (green)
    for cls_idx, box in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        
    # Draw predicted boxes (red)
    for i, (cls_idx, box) in enumerate(preds):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        
    out_path = os.path.join(out_dir, os.path.basename(img_path))
    cv2.imwrite(out_path, img)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', '-w', required=True)
    parser.add_argument('--data', '-d', default='dataset.yaml')
    parser.add_argument('--imgsz', type=int, default=544)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.5)
    parser.add_argument('--out_dir', type=str, default='results')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, 'comparison'), exist_ok=True)


    data_dir = os.path.splitext(args.data)[0]
    data_cfg = read_data_yaml(args.data)
    names = data_cfg.get('names') or {}
    # names might be dict or list
    if isinstance(names, dict):
        class_names = [names[i] for i in sorted(names.keys(), key=int)]
    else:
        class_names = list(names)
    nc = len(class_names)


    # background class index
    bg_idx = nc

    # initialize confusion matrix (nc+1) x (nc+1)
    cm = np.zeros((nc + 1, nc + 1), dtype=int)

    imgs = find_test_images(data_cfg, data_dir)
    if not imgs:
        print("No test images found.")
        sys.exit(1)

    print(f"Found {len(imgs)} images; classes: {nc}")

    model = YOLO(args.weights)

    # disable showing labels/conf in overrides (visualization)
    try:
        model.overrides['show_labels'] = False
        model.overrides['show_conf'] = False
    except Exception:
        pass

    for img_path in imgs:
        if not os.path.exists(img_path):
            print(f"skip missing image: {img_path}")
            continue
        # get image size
        if Image is None:
            raise RuntimeError("Pillow is required to read image sizes: pip install Pillow")
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        # read ground-truths
        lbl = label_for_image(img_path, data_cfg, data_dir)
        gts = parse_label_file(lbl, img_w, img_h)

        # run prediction for this image
        res = model.predict(source=img_path, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False, show_labels=False, show_conf=False, save=True, project=args.out_dir, name='predictions', exist_ok=True)
        # results list; take first
        if not res:
            preds = []
        else:
            r = res[0]
            # boxes may be in r.boxes
            preds = []
            if hasattr(r, 'boxes') and r.boxes is not None:
                boxes = r.boxes
                try:
                    xyxy = boxes.xyxy.cpu().numpy()
                    cls = boxes.cls.cpu().numpy().astype(int)
                except Exception:
                    # fallback if numpy not available on boxes
                    xyxy = np.array(boxes.xyxy).astype(float)
                    cls = np.array(boxes.cls).astype(int)
                for b, c in zip(xyxy, cls):
                    preds.append((int(c), [float(b[0]), float(b[1]), float(b[2]), float(b[3])]))
        img = cv2.imread(img_path)
        if img is None:
            return None
        h, w = img.shape[:2]
        thickness = max(1, int(round(min(w, h) / 500)))
        font_scale = max(0.4, min(w, h) / 1000)

        # matching
        matched_pred = set()
        for gt_idx, (gt_cls, gt_box) in enumerate(gts):
            best_iou = 0.0
            best_j = -1
            
            for j, (p_cls, p_box) in enumerate(preds):
                if j in matched_pred:
                    continue
                i = iou_xyxy(gt_box, p_box)
                if i > best_iou:
                    best_iou = i
                    best_j = j
            if best_j >= 0 and best_iou >= args.iou:
                # matched TP
                p_cls = preds[best_j][0]
                cm[p_cls, gt_cls] += 1 
                matched_pred.add(best_j)
                box = gt_box
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                color = (0, 255, 0) # green for TP
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
                    

            else:
                # missed GT -> count as background prediction
                # FN
                cm[bg_idx, gt_cls] += 1
                box = gt_box
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                color = (0, 0, 255) # red for FN
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        # any predictions not matched are false positives
        for j, (p_cls, p_box) in enumerate(preds):
            if j not in matched_pred:
                # FP
                cm[p_cls, bg_idx] += 1
                box = p_box
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                color = (255, 0, 0) # blue for FP
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # save comparison image showing GT (green) and predictions (red)
        try:
            out_path = os.path.join(args.out_dir, 'comparison', os.path.basename(img_path))
            cv2.imwrite(out_path, img)
            
        except Exception as e:
            print('Warning: failed to save comparison image for', img_path, '-', e)

    class_names.append('background')
    # Overall test-set precision and recall (micro)
    overall_p, overall_r = compute_overall_precision_recall(cm, nc, bg_idx)
    print("\nOverall (test set):")
    print(f" - Precision: {overall_p:.4f}")
    print(f" - Recall:    {overall_r:.4f}")
    plt.figure(figsize=(8, 6))

    sns.heatmap(cm, 
                annot=True, 
                fmt='d', 
                cmap="Blues",
                cbar=True,  # 顯示顏色條
                linewidths=.5, # 格子線寬
                )

    # 設定標籤
    tick_marks = np.arange(len(class_names))
    
    # x 軸 (預測標籤)
    plt.xticks(tick_marks + 0.5, class_names, rotation=45, ha='right', fontsize=12)
    plt.xlabel('Truth', fontsize=14)
    
    # y 軸 (真實標籤)
    plt.yticks(tick_marks + 0.5, class_names, rotation=0, fontsize=12)
    plt.ylabel('Predicted', fontsize=14)
    
    plt.title('Confusion Matrix', fontsize=16)
    plt.tight_layout()
    cm_out_path = os.path.join(args.out_dir, 'confusion_matrix.png')

    plt.savefig(cm_out_path)
    print(f"all results saved to {args.out_dir}")

   

if __name__ == '__main__':
    main()
