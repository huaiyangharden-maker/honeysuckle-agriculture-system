import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


class CLAHEEnhancer:
    """
    Contrast Limited Adaptive Histogram Equalization (CLAHE) for enhancing
    image quality under complex lighting conditions in field environments.
    Reference: "Contrast Limited Adaptive Histogram Equalization" (Zuiderveld, 1994)
    """
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def enhance(self, image):
        """
        Apply CLAHE to RGB image.
        Args:
            image: numpy array in RGB format
        Returns:
            enhanced image in RGB format
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            l_enhanced = self.clahe.apply(l)
            lab_enhanced = cv2.merge([l_enhanced, a, b])
            enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        else:
            enhanced = self.clahe.apply(image)

        return enhanced

    def __call__(self, image):
        return self.enhance(image)


class ImagePreprocessor:
    """
    Complete image preprocessing pipeline for honeysuckle disease detection.
    Includes resizing, normalization, CLAHE enhancement, and augmentation.
    """
    def __init__(self, cfg=None):
        if cfg is None:
            cfg = {
                'input_size': [640, 640],
                'normalize_mean': [0.485, 0.456, 0.406],
                'normalize_std': [0.229, 0.224, 0.225],
                'clahe': {
                    'enabled': True,
                    'clip_limit': 2.0,
                    'tile_grid_size': [8, 8]
                }
            }

        self.input_size = tuple(cfg.get('input_size', [640, 640]))
        self.normalize_mean = cfg.get('normalize_mean', [0.485, 0.456, 0.406])
        self.normalize_std = cfg.get('normalize_std', [0.229, 0.224, 0.225])

        clahe_cfg = cfg.get('clahe', {})
        self.clahe_enabled = clahe_cfg.get('enabled', True)
        self.clahe = CLAHEEnhancer(
            clip_limit=clahe_cfg.get('clip_limit', 2.0),
            tile_grid_size=tuple(clahe_cfg.get('tile_grid_size', [8, 8]))
        )

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.normalize_mean, std=self.normalize_std)
        ])

    def preprocess_image(self, image, enhance=True):
        """
        Preprocess single image for inference.
        Args:
            image: PIL Image or numpy array
            enhance: whether to apply CLAHE
        Returns:
            tensor: preprocessed image tensor
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image)
        elif isinstance(image, torch.Tensor):
            return image

        if enhance and self.clahe_enabled:
            image = self.clahe.enhance(image)

        image_pil = Image.fromarray(image)
        image_resized = image_pil.resize(self.input_size, Image.BILINEAR)

        tensor = self.transform(image_resized)

        return tensor

    def preprocess_batch(self, images, enhance=True):
        """
        Preprocess batch of images.
        Args:
            images: list of PIL Images or numpy arrays
            enhance: whether to apply CLAHE
        Returns:
            tensor: batch tensor of shape (B, C, H, W)
        """
        tensors = []
        for img in images:
            tensor = self.preprocess_image(img, enhance=enhance)
            tensors.append(tensor)

        return torch.stack(tensors)

    def apply_clahe(self, image):
        """
        Apply CLAHE enhancement only.
        """
        return self.clahe.enhance(image)

    def denormalize(self, tensor):
        """
        Denormalize tensor back to image.
        """
        mean = torch.tensor(self.normalize_mean).view(3, 1, 1)
        std = torch.tensor(self.normalize_std).view(3, 1, 1)

        if tensor.is_cuda:
            mean = mean.cuda()
            std = std.cuda()

        denorm = tensor * std + mean
        denorm = torch.clamp(denorm, 0, 1)

        return denorm


class DataAugmentation:
    """
    Data augmentation pipeline for training with various image transformations.
    Implements HSV augmentation, flipping, mosaic, and mixup.
    """
    def __init__(self, cfg=None):
        if cfg is None:
            cfg = {
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 0.0,
                'translate': 0.1,
                'scale': 0.5,
                'shear': 0.0,
                'perspective': 0.0,
                'flipud': 0.0,
                'fliplr': 0.5,
                'mosaic': 1.0,
                'mixup': 0.0
            }

        self.hsv_h = cfg.get('hsv_h', 0.015)
        self.hsv_s = cfg.get('hsv_s', 0.7)
        self.hsv_v = cfg.get('hsv_v', 0.4)
        self.degrees = cfg.get('degrees', 0.0)
        self.translate = cfg.get('translate', 0.1)
        self.scale = cfg.get('scale', 0.5)
        self.shear = cfg.get('shear', 0.0)
        self.perspective = cfg.get('perspective', 0.0)
        self.flipud = cfg.get('flipud', 0.0)
        self.fliplr = cfg.get('fliplr', 0.5)
        self.mosaic = cfg.get('mosaic', 1.0)
        self.mixup = cfg.get('mixup', 0.0)

    def augment_hsv(self, image):
        """
        Apply HSV color space augmentation.
        """
        r = np.random.uniform(-1, 1, 3) * [self.hsv_h, self.hsv_s, self.hsv_v] + 1
        hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))

        dtype = image.dtype
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

        img_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB, dst=image)

        return image

    def random_perspective(self, image, boxes):
        """
        Apply random perspective transformation.
        """
        h, w = image.shape[:2]
        matrix = np.eye(3)

        if self.perspective > 0:
            pts = np.array([
                [0, 0],
                [w, 0],
                [w, h],
                [0, h]
            ])
            displacement = np.random.uniform(-self.perspective, self.perspective, (4, 2))
            pts += displacement

            matrix = cv2.getPerspectiveTransform(
                np.float32(pts),
                np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            )
            image = cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

        return image, matrix[:2]

    def random_flip(self, image, boxes):
        """
        Apply random horizontal/vertical flip.
        """
        if np.random.random() < self.fliplr:
            image = np.fliplr(image)
            if boxes.size > 0:
                boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]

        if np.random.random() < self.flipud:
            image = np.flipud(image)
            if boxes.size > 0:
                boxes[:, [1, 3]] = image.shape[0] - boxes[:, [3, 1]]

        return image, boxes

    def __call__(self, image, boxes=None, labels=None):
        """
        Apply full augmentation pipeline.
        """
        image = self.augment_hsv(image)

        image, _ = self.random_perspective(image, boxes if boxes is not None else np.array([]))

        if boxes is not None and len(boxes) > 0:
            image, boxes = self.random_flip(image, boxes)

        return image, boxes, labels


def create_preprocessor(cfg=None):
    """
    Factory function to create preprocessor.
    """
    return ImagePreprocessor(cfg)


def create_augmenter(cfg=None):
    """
    Factory function to create augmenter.
    """
    return DataAugmentation(cfg)
