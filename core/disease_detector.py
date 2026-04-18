import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import os


class NMS:
    def __init__(self, conf_threshold=0.25, iou_threshold=0.45):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def compute_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union = area1 + area2 - intersection

        return intersection / (union + 1e-7)

    def __call__(self, detections):
        if len(detections) == 0:
            return []

        detections = sorted(detections, key=lambda x: x['score'], reverse=True)

        keep = []
        while detections:
            current = detections.pop(0)
            keep.append(current)

            detections = [
                det for det in detections
                if det['class'] != current['class'] or
                self.compute_iou(current['box'], det['box']) < self.iou_threshold
            ]

        return keep


class DiseaseClassifier:
    """
    使用真实训练的MobileNetV2模型进行病害分类
    """
    def __init__(self, model_path=None, class_names=None, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.class_names = class_names or [
            "金银花健康", "金银花白粉病", "金银花叶斑病", "金银花锈病",
            "金银花细菌性斑点", "金银花枯萎病", "金银花腐烂病"
        ]

        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier[1] = torch.nn.Sequential(
            torch.nn.Dropout(0.4),
            torch.nn.Linear(self.model.classifier[1].in_features, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, len(self.class_names))
        )

        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            print(f"✅ Loaded model from {model_path}")
        else:
            print("⚠️ Using mock classifier (no model loaded)")

        self.model.to(self.device)
        self.model.eval()

    def classify(self, roi):
        """
        Classify disease type from ROI.
        Returns top-k predictions.
        """
        if isinstance(roi, np.ndarray):
            roi = Image.fromarray(roi)

        img_tensor = self.transform(roi).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)

        top1_idx = predicted.item()
        top1_score = confidence.item()
        top1_class = self.class_names[top1_idx]

        top5_probs, top5_indices = torch.topk(probs, min(5, len(self.class_names)))
        top5 = [(self.class_names[idx], float(prob)) for idx, prob in zip(top5_indices[0], top5_probs[0])]

        return {
            'top1_class': top1_class,
            'top1_score': float(top1_score),
            'top5': top5
        }


class DiseaseDetector:
    """
    Complete disease detection system combining detection and classification.
    """
    def __init__(self, cfg=None, model_path=None):
        if cfg is None:
            cfg = {
                'confidence_threshold': 0.25,
                'iou_threshold': 0.45,
                'max_detections': 300,
            }

        self.conf_threshold = cfg.get('confidence_threshold', 0.25)
        self.iou_threshold = cfg.get('iou_threshold', 0.45)
        self.max_detections = cfg.get('max_detections', 300)

        self.class_names = [
            "金银花健康", "金银花白粉病", "金银花叶斑病", "金银花锈病",
            "金银花细菌性斑点", "金银花枯萎病", "金银花腐烂病"
        ]

        self.nms = NMS(conf_threshold=self.conf_threshold, iou_threshold=self.iou_threshold)

        sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 从配置文件获取模型路径
        model_config = cfg.get('model', {}) if cfg else {}
        default_model_path = model_config.get('path', "outputs/金银花病害识别/best_model.pth")
        
        model_path = model_path or default_model_path
        if not os.path.isabs(model_path):
            model_path = os.path.join(sys_path, model_path)

        self.classifier = DiseaseClassifier(
            model_path=model_path,
            class_names=self.class_names
        )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def detect(self, image, model=None, use_ultralytics=False):
        """
        Perform disease detection on image.
        Directly performs disease classification without Step1 honeysuckle check.
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image)

        height, width = image.shape[:2]

        result = self.classifier.classify(image)

        is_healthy = "健康" in result['top1_class']

        detection = {
            'box': [0, 0, width, height],
            'score': result['top1_score'],
            'class': self.class_names.index(result['top1_class']) if result['top1_class'] in self.class_names else 0,
            'class_name': result['top1_class'],
            'top5': result['top5'],
            'is_healthy': is_healthy,
            'is_honeysuckle': True
        }

        disease_counts = {}
        if not is_healthy:
            disease_counts[result['top1_class']] = 1

        return {
            'detections': [detection],
            'image_shape': (height, width),
            'total_detections': 0 if is_healthy else 1,
            'disease_counts': disease_counts,
            'is_healthy': is_healthy,
            'is_honeysuckle': True,
            'honeysuckle_confidence': 1.0
        }

    def classify_roi(self, roi):
        return self.classifier.classify(roi)

    def get_detection_stats(self, detections):
        if not detections:
            return {
                'total': 0,
                'by_class': {},
                'avg_confidence': 0.0
            }

        scores = [d['score'] for d in detections]
        by_class = defaultdict(int)
        for d in detections:
            by_class[d.get('class_name', 'unknown')] += 1

        return {
            'total': len(detections),
            'by_class': dict(by_class),
            'avg_confidence': float(np.mean(scores)) if scores else 0.0
        }


def create_disease_detector(cfg=None, model_path=None):
    return DiseaseDetector(cfg, model_path)
