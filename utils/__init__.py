"""
金银花长势监测及病虫害识别智慧农业系统
Honeysuckle Growth Monitoring and Disease Identification System

Utility module initialization
"""

from utils.preprocessing import ImagePreprocessor, CLAHEEnhancer, create_preprocessor
from utils.augmentation import DataAugmenter, DatasetAugmenter, create_dataset_augmenter
from utils.visualization import (
    VisualizationGenerator,
    StatisticsManager,
    ReportGenerator,
    create_visualization_generator,
    create_statistics_manager,
    create_report_generator
)

__version__ = "1.0.0"

__all__ = [
    'ImagePreprocessor',
    'CLAHEEnhancer',
    'create_preprocessor',
    'DataAugmenter',
    'DatasetAugmenter',
    'create_dataset_augmenter',
    'VisualizationGenerator',
    'StatisticsManager',
    'ReportGenerator',
    'create_visualization_generator',
    'create_statistics_manager',
    'create_report_generator',
]
