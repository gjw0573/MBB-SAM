import os
import cv2
import torch
import csv
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from groundingdino.util.evaluation import visualize_predictions
from groundingdino.util.misc import nested_tensor_from_tensor_list
from groundingdino.datasets.dataset import GroundingDINODataset
from groundingdino.util.inference import load_model
from config import ConfigurationManager

def setup_data_loader(data_config, batch_size):
    
    eval_dataset = GroundingDINODataset(
        data_config.val_dir,
        data_config.val_ann
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=1,
        collate_fn=lambda x: tuple(zip(*x))
    )
    return eval_loader


def compute_iou(box1, box2, epsilon=1e-6):
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    iou_matrix = np.zeros((box1.shape[0], box2.shape[0]))
    for i in range(box1.shape[0]):
        for j in range(box2.shape[0]):
            xx1 = max(box1[i,0], box2[j,0])
            yy1 = max(box1[i,1], box2[j,1])
            xx2 = min(box1[i,2], box2[j,2])
            yy2 = min(box1[i,3], box2[j,3])
            w = max(0, xx2 - xx1)
            h = max(0, yy2 - yy1)
            inter = w * h 
            union = area1[i] + area2[j] - inter
            iou_matrix[i,j] = inter / (union + epsilon) if (union + epsilon) > 0 else 0
    return iou_matrix


def prepare_batch(batch, device="cuda"):

    images, targets = batch
    
    # Convert list of images to NestedTensor and move to device
    if isinstance(images, (list, tuple)):
        images = nested_tensor_from_tensor_list(images)
    images = images.to(device)
    
    # Process targets
    captions = []
    for target in targets:
        target['boxes'] = target['boxes'].to(device)
        target['size'] = target['size'].to(device)
        target['labels'] = target['labels'].to(device)
        
        # Save original image for visualization
        if 'orig_size' in target:
            h, w = target['orig_size']
            if 'orig_img' not in target and 'img' in target:
                target['orig_img'] = target['img']
        
        captions.append(target['caption'])
    
    return images, targets, captions


def visualize_results(results, save_dir, iou_threshold=0.3):
    
    all_ious = []
    all_precisions = []
    all_recalls = []
    all_f1s = []
    per_image_results = []

    TP_global = 0
    FP_global = 0
    FN_global = 0
    
    csv_path = os.path.join(save_dir, "metrics.csv")    
    with open(csv_path, mode="w", newline="") as f:   # 创建CSV
        csv_writer = csv.writer(f)
        csv_writer.writerow(["name", "precision", "recall", "F1", "IoU"]) 

    for idx, result in tqdm(enumerate(results), total=len(results), desc="Visualizing", dynamic_ncols=True):  # 每一个样本表示一张图片
        
        img = result['image'].copy()
        pred_boxes = result['pred_boxes']
        pred_scores = result['pred_scores']
        gt_boxes = result['gt_boxes']
        caption = result['caption']
        names = result['image_names'][0]
        class_name = result['class_name'][0][0]
        
        matched_gt = set()
        matched_pred = set()
        ious = []

        tp, fp, fn = 0, 0, 0
        
        if len(pred_boxes) > 0 and len(gt_boxes) > 0:
            iou_matrix = compute_iou(pred_boxes, gt_boxes)
            for i in range(iou_matrix.shape[0]):
                j = np.argmax(iou_matrix[i])
                max_iou = iou_matrix[i, j]
                if max_iou >= iou_threshold and j not in matched_gt:
                    tp += 1
                    matched_gt.add(j)
                    matched_pred.add(i)
                    ious.append(max_iou)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)
        elif len(pred_boxes) == 0:
            fn += len(gt_boxes)
        elif len(gt_boxes) == 0:
            fp += len(pred_boxes)
        
         # 单图指标
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        mean_iou = np.mean(ious) if ious else 0

        all_ious.append(mean_iou)
        all_precisions.append(precision)
        all_recalls.append(recall)
        all_f1s.append(f1)
        
        tqdm.write(f"\n{names}: precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}, iou={mean_iou:.4f}")
        
        with open(csv_path, mode="a", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([names, f"{precision:.6f}", f"{recall:.6f}", f"{f1:.6f}", f"{mean_iou:.6f}"])   

        per_image_results.append({
            'image': names,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'iou': mean_iou,
            'tp': tp,
            'fp': fp,
            'fn': fn
        })

        # 全局统计
        TP_global += tp
        FP_global += fp
        FN_global += fn
        
        # 画l蓝色的GT
        for box in gt_boxes:
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.putText(img, f"GT", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
            cv2.putText(img, f"gt: ({x1},{y1},{x2},{y2})", (5, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 绿色预测结果+置信度
        for box, score in zip(pred_boxes, pred_scores):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(img, f"{class_name},{score:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(img, f"pred: ({x1},{y1},{x2},{y2})", (5, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        # Add caption to the image
        # cv2.putText(img, f"Precision: {precision}", (5, 20),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        # cv2.putText(img, f"Recall: {recall}", (5, 30),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        # cv2.putText(img, f"F1: {f1}", (5, 40),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        cv2.putText(img, f"IoU: {mean_iou:.4f}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                  
        # Save the image
        output_path = os.path.join(save_dir, f"{names}.png")
        cv2.imwrite(output_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    print(f"Saved {len(results)} visualizations to {save_dir}")

    # 全局平均（所有图片平均）
    avg_precision = np.mean(all_precisions)
    avg_recall = np.mean(all_recalls)
    avg_f1 = np.mean(all_f1s)
    avg_mean_iou = np.mean(all_ious)
    # 全局混淆指标
    global_precision = TP_global / (TP_global + FP_global) if (TP_global + FP_global) > 0 else 0
    global_recall = TP_global / (TP_global + FN_global) if (TP_global + FN_global) > 0 else 0
    global_f1 = 2 * global_precision * global_recall / (global_precision + global_recall) if (global_precision + global_recall) > 0 else 0

    print("\n=== Mean Metrics ===")
    print(f"Per Image precision={avg_precision:.4f}, recall={avg_recall:.4f}, f1={avg_f1:.4f}, mean_iou={avg_mean_iou:.4f}")
    print(f"Per BBOX precision={global_precision:.4f}, recall={global_recall:.4f}, f1={global_f1:.4f}")
    
    with open(csv_path, mode="a", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["average", f"{avg_precision:.6f}", f"{avg_recall:.6f}", f"{avg_f1:.6f}", f"{avg_mean_iou:.6f}"])    
    
    metrics = {
        "per_image": per_image_results,
        "mean": {
            "avg_precision": avg_precision,
            "avg_recall": avg_recall,
            "avg_f1": avg_f1,
            "avg_mean_iou": avg_mean_iou,
            "global_precision": global_precision,
            "global_recall": global_recall,
            "global_f1": global_f1
        }
    }
    metrics_path = os.path.join(save_dir, "metrics.pth")
    torch.save(metrics, metrics_path)
    print(f"saved metrics to {metrics_path}")
                

if __name__ == "__main__":
    # Config file of the prediction, the model weights can be complete model weights but if use_lora is true then lora_wights should also be present see example
    ## config file
    config_path="configs/test_config.yaml"
    save_dir = "test_output"
    device = "cuda"
    os.makedirs(save_dir, exist_ok=True)
    
    data_config, model_config, training_config = ConfigurationManager.load_config(config_path)
    # 获取父目录的路径，再提取最后一部分
    parent_dir = os.path.dirname(data_config.val_ann)  # 获取父目录路径
    dataset_name = os.path.basename(parent_dir)  # 提取父目录名称
    weights_name = os.path.basename(model_config.lora_weights).split(".")[0]
    model = load_model(model_config,training_config.use_lora, device=device).to(device)
    eval_loader = setup_data_loader(data_config, batch_size=1) #批量大小设为1
    prepare_batch_fn = lambda batch: prepare_batch(batch, device=device)
    
    # Visualize predictions
    results = visualize_predictions(
        model, 
        eval_loader, 
        prepare_batch_fn, 
        num_samples=float('inf'), #不需要指定特定可视化数目
        score_threshold=0.25,
        device=device
    ) #此时返回的是一个列表，表中每个元素代表一张图片的图像，预测框，真实框，名称等信息
    
    # Save visualizations
    vis_dir = os.path.join(save_dir, f"{weights_name}_{dataset_name}")
    os.makedirs(vis_dir, exist_ok=True)
    visualize_results(results, save_dir=vis_dir)