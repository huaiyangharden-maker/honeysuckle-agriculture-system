import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GreenCoverageAnalyzer:
    """
    Analyze green plant coverage in the image.
    Uses color segmentation in HSV space to identify healthy plant regions.
    """
    def __init__(self, green_lower=(35, 30, 30), green_upper=(85, 255, 255)):
        self.green_lower = np.array(green_lower)
        self.green_upper = np.array(green_upper)

    def analyze(self, image):
        """
        Calculate green coverage ratio.
        Args:
            image: numpy array RGB
        Returns:
            coverage_ratio: float (0-1)
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.green_lower, self.green_upper)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        green_pixels = np.count_nonzero(mask)
        total_pixels = mask.size

        coverage_ratio = green_pixels / total_pixels

        return coverage_ratio

    def get_coverage_level(self, coverage_ratio):
        """
        Classify coverage into levels.
        """
        if coverage_ratio > 0.9:
            return 1, "覆盖率>90%"
        elif coverage_ratio >= 0.7:
            return 2, "覆盖率70%-90%"
        elif coverage_ratio >= 0.5:
            return 3, "覆盖率50%-70%"
        else:
            return 4, "覆盖率<50%"


class ColorAnalyzer:
    """
    Analyze image color features to assess plant health.
    Calculates color indices like green index, yellowness, etc.
    """
    def __init__(self):
        pass

    def analyze(self, image):
        """
        Analyze color features.
        Returns:
            health_score: float (0-100)
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        h, s, v = cv2.split(hsv)

        green_mask = cv2.inRange(hsv, np.array([35, 30, 30]), np.array([85, 255, 255]))
        green_ratio = np.count_nonzero(green_mask) / green_mask.size

        yellow_mask = cv2.inRange(hsv, np.array([15, 30, 30]), np.array([35, 255, 255]))
        yellow_ratio = np.count_nonzero(yellow_mask) / yellow_mask.size

        brown_mask = cv2.inRange(hsv, np.array([0, 30, 30]), np.array([15, 255, 255]))
        brown_ratio = np.count_nonzero(brown_mask) / brown_mask.size

        health_score = (green_ratio * 100) - (yellow_ratio * 50) - (brown_ratio * 70)

        health_score = max(0, min(100, health_score))

        return health_score

    def get_health_level(self, health_score):
        """
        Classify health score into levels.
        """
        if health_score >= 90:
            return 1, "一级(优秀)"
        elif health_score >= 75:
            return 2, "二级(良好)"
        elif health_score >= 60:
            return 3, "三级(一般)"
        elif health_score >= 40:
            return 4, "四级(较差)"
        else:
            return 5, "五级(差)"


class TextureAnalyzer:
    """
    Analyze plant texture features for growth stage assessment.
    Uses edge detection and texture metrics.
    """
    def __init__(self):
        pass

    def analyze(self, image):
        """
        Analyze texture features.
        Returns:
            texture_score: float (0-100)
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / edges.size

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()

        texture_score = min(100, (edge_density * 500) + (variance / 100))

        return texture_score

    def estimate_growth_stage(self, texture_score, coverage_ratio):
        """
        Estimate growth stage based on texture and coverage.
        """
        if coverage_ratio < 0.2:
            return 1, "幼苗期"
        elif coverage_ratio < 0.5:
            if texture_score < 30:
                return 2, "抽蔓期"
            else:
                return 2, "抽蔓期"
        elif coverage_ratio < 0.8:
            return 3, "开花期"
        else:
            if texture_score < 40:
                return 4, "结果期"
            else:
                return 5, "成熟期"


class GrowthAssessmentModel(nn.Module):
    """
    Deep learning model for comprehensive growth assessment.
    Combines CNN features with traditional computer vision metrics.
    """
    def __init__(self, num_classes=8):
        super(GrowthAssessmentModel, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class GrowthAssessment:
    """
    Comprehensive growth assessment system for honeysuckle.
    Evaluates health, coverage, and growth stage.
    """
    def __init__(self, cfg=None):
        self.green_analyzer = GreenCoverageAnalyzer()
        self.color_analyzer = ColorAnalyzer()
        self.texture_analyzer = TextureAnalyzer()

        self.growth_model = None

        if cfg is None:
            cfg = {
                'health_weight': 0.5,
                'coverage_weight': 0.3,
                'texture_weight': 0.2
            }

        self.weights = {
            'health': cfg.get('health_weight', 0.5),
            'coverage': cfg.get('coverage_weight', 0.3),
            'texture': cfg.get('texture_weight', 0.2)
        }

    def assess(self, image, use_deep_model=False, is_healthy=None):
        """
        Perform comprehensive growth assessment.
        Args:
            image: PIL Image or numpy array
            use_deep_model: whether to use deep learning model
            is_healthy: override health score based on disease detection result
        Returns:
            dict with assessment results
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        coverage_ratio = self.green_analyzer.analyze(image)
        coverage_level, coverage_name = self.green_analyzer.get_coverage_level(coverage_ratio)

        health_score = self.color_analyzer.analyze(image)
        if is_healthy is True:
            health_score = max(health_score, 85)
        elif is_healthy is False:
            health_score = min(health_score, 60)

        health_level, health_name = self.color_analyzer.get_health_level(health_score)

        texture_score = self.texture_analyzer.analyze(image)
        growth_stage, stage_name = self.texture_analyzer.estimate_growth_stage(texture_score, coverage_ratio)

        combined_score = (health_score * self.weights['health'] +
                          coverage_ratio * 100 * self.weights['coverage'] +
                          texture_score * self.weights['texture'])

        overall_level, overall_name = self._get_overall_level(combined_score)

        result = {
            'health_score': float(health_score),
            'health_level': health_level,
            'health_name': health_name,
            'coverage_ratio': float(coverage_ratio),
            'coverage_level': coverage_level,
            'coverage_name': coverage_name,
            'texture_score': float(texture_score),
            'growth_stage': growth_stage,
            'stage_name': stage_name,
            'combined_score': float(combined_score),
            'overall_level': overall_level,
            'overall_name': overall_name,
            'is_healthy': health_level <= 2 and coverage_level <= 2
        }

        return result

    def _get_overall_level(self, score):
        """
        Get overall assessment level from combined score.
        """
        if score >= 85:
            return 1, "一级(优秀)"
        elif score >= 70:
            return 2, "二级(良好)"
        elif score >= 55:
            return 3, "三级(一般)"
        elif score >= 35:
            return 4, "四级(较差)"
        else:
            return 5, "五级(差)"

    def batch_assess(self, images):
        """
        Assess multiple images.
        """
        results = []
        for img in images:
            result = self.assess(img)
            results.append(result)
        return results


def create_growth_assessment(cfg=None):
    """
    Factory function to create growth assessment system.
    """
    return GrowthAssessment(cfg)
