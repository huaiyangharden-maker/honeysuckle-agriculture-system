"""
金银花长势监测及病虫害识别智慧农业系统
Honeysuckle Growth Monitoring and Disease Identification System

Core module initialization
"""

from core.backbone import MobileNetV2SE, SEAttention, build_mobilenetv2_se
from core.yolov8 import YOLOv8Detector, YOLOv8Neck, YOLOv8Head, build_yolov8
from core.losses import YOLOv8Loss, DetectionLoss, ciou_loss, FocalLoss
from core.disease_detector import DiseaseDetector, create_disease_detector
from core.growth_assessment import GrowthAssessment, create_growth_assessment
from core.prevention import PreventionRecommender, create_prevention_recommender

__version__ = "1.0.0"
__author__ = "Honeysuckle Agriculture Team"

__all__ = [
    'MobileNetV2SE',
    'SEAttention',
    'build_mobilenetv2_se',
    'YOLOv8Detector',
    'YOLOv8Neck',
    'YOLOv8Head',
    'build_yolov8',
    'YOLOv8Loss',
    'DetectionLoss',
    'ciou_loss',
    'FocalLoss',
    'DiseaseDetector',
    'create_disease_detector',
    'GrowthAssessment',
    'create_growth_assessment',
    'PreventionRecommender',
    'create_prevention_recommender',
]
