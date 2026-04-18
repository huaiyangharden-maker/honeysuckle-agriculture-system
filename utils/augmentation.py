import os
import cv2
import numpy as np
import random
from tqdm import tqdm
from PIL import Image
import shutil
import yaml


class DataAugmenter:
    """
    Comprehensive data augmentation for honeysuckle disease detection.
    Implements various augmentation techniques including HSV, flip, rotate,
    mosaic, mixup, and advanced geometric transformations.
    """
    def __init__(self, cfg=None):
        if cfg is None:
            cfg = self._default_config()

        self.hsv_h = cfg.get('hsv_h', 0.015)
        self.hsv_s = cfg.get('hsv_s', 0.7)
        self.hsv_v = cfg.get('hsv_v', 0.4)
        self.degrees = cfg.get('degrees', 10.0)
        self.translate = cfg.get('translate', 0.1)
        self.scale = cfg.get('scale', 0.5)
        self.shear = cfg.get('shear', 2.0)
        self.perspective = cfg.get('perspective', 0.001)
        self.flipud = cfg.get('flipud', 0.0)
        self.fliplr = cfg.get('fliplr', 0.5)
        self.mosaic = cfg.get('mosaic', 0.5)
        self.mixup = cfg.get('mixup', 0.0)

    def _default_config(self):
        return {
            'hsv_h': 0.015,
            'hsv_s': 0.4,
            'hsv_v': 0.2,
            'degrees': 10.0,
            'translate': 0.1,
            'scale': 0.3,
            'shear': 2.0,
            'perspective': 0.001,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 0.0,
            'mixup': 0.0
        }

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

    def augment_perspective(self, image, boxes=None):
        """
        Apply random perspective transformation.
        """
        h, w = image.shape[:2]

        pts = np.array([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ], dtype=np.float32)

        ratio = self.perspective
        displacement = np.random.uniform(-ratio, ratio, (4, 2)) * [[w, h]]
        pts += displacement

        matrix = cv2.getPerspectiveTransform(
            pts,
            np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        )

        image = cv2.warpPerspective(
            image, matrix, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )

        if boxes is not None and len(boxes) > 0:
            boxes = self._transform_boxes(boxes, matrix)

        return image, boxes

    def _transform_boxes(self, boxes, matrix):
        """
        Transform bounding boxes according to perspective matrix.
        """
        transformed_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box
            corners = np.array([
                [x1, y1, 1],
                [x2, y1, 1],
                [x2, y2, 1],
                [x1, y2, 1]
            ]).T

            transformed_corners = matrix @ corners
            transformed_corners = transformed_corners[:2] / transformed_corners[2]

            x_min = np.min(transformed_corners[0])
            y_min = np.min(transformed_corners[1])
            x_max = np.max(transformed_corners[0])
            y_max = np.max(transformed_corners[1])

            transformed_boxes.append([x_min, y_min, x_max, y_max])

        return np.array(transformed_boxes)

    def augment_rotation(self, image, boxes=None):
        """
        Apply random rotation.
        """
        angle = np.random.uniform(-self.degrees, self.degrees)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)

        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(
            image, matrix, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )

        if boxes is not None and len(boxes) > 0:
            boxes = self._rotate_boxes(boxes, matrix, center, angle)

        return image, boxes

    def _rotate_boxes(self, boxes, matrix, center, angle):
        """
        Rotate bounding boxes.
        """
        rotated_boxes = []
        angle_rad = np.deg2rad(angle)

        for box in boxes:
            x1, y1, x2, y2 = box
            corners = np.array([
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ])

            cx, cy = center
            corners_rotated = np.array([
                [
                    cx + (x - cx) * np.cos(angle_rad) - (y - cy) * np.sin(angle_rad),
                    cy + (x - cx) * np.sin(angle_rad) + (y - cy) * np.cos(angle_rad)
                ]
                for x, y in corners
            ])

            x_min = np.min(corners_rotated[:, 0])
            y_min = np.min(corners_rotated[:, 1])
            x_max = np.max(corners_rotated[:, 0])
            y_max = np.max(corners_rotated[:, 1])

            rotated_boxes.append([x_min, y_min, x_max, y_max])

        return np.array(rotated_boxes)

    def augment_flip(self, image, boxes=None):
        """
        Apply random horizontal/vertical flip.
        """
        if np.random.random() < self.fliplr:
            image = np.fliplr(image)
            if boxes is not None and len(boxes) > 0:
                w = image.shape[1]
                boxes = boxes.copy()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        if np.random.random() < self.flipud:
            image = np.flipud(image)
            if boxes is not None and len(boxes) > 0:
                h = image.shape[0]
                boxes = boxes.copy()
                boxes[:, [1, 3]] = h - boxes[:, [3, 1]]

        return image, boxes

    def augment_translate(self, image, boxes=None):
        """
        Apply random translation.
        """
        h, w = image.shape[:2]

        tx = np.random.uniform(-self.translate, self.translate) * w
        ty = np.random.uniform(-self.translate, self.translate) * h

        matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        image = cv2.warpAffine(
            image, matrix, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )

        if boxes is not None and len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, [0, 2]] += tx
            boxes[:, [1, 3]] += ty

        return image, boxes

    def augment_scale(self, image, boxes=None):
        """
        Apply random scaling.
        """
        scale = np.random.uniform(1 - self.scale, 1 + self.scale)
        h, w = image.shape[:2]

        new_h, new_w = int(h * scale), int(w * scale)
        image = cv2.resize(image, (new_w, new_h))

        if scale < 1:
            pad_top = (h - new_h) // 2
            pad_bottom = h - new_h - pad_top
            pad_left = (w - new_w) // 2
            pad_right = w - new_w - pad_left
            image = cv2.copyMakeBorder(
                image, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_REPLICATE
            )
        else:
            image = cv2.resize(image, (w, h))

        if boxes is not None and len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, :] *= scale

        return image, boxes

    def augment_mosaic(self, images, boxes_list=None):
        """
        Combine 4 images into one mosaic.
        """
        if len(images) < 4:
            return images[0] if len(images) > 0 else None, boxes_list

        h, w = images[0].shape[:2]
        mosaic_img = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)

        positions = [(0, 0), (w, 0), (0, h), (w, h)]

        for i, (img, pos) in enumerate(zip(images[:4], positions)):
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            mosaic_img[pos[1]:pos[1]+h, pos[0]:pos[0]+w] = img

        mosaic_img = cv2.resize(mosaic_img, (w, h))

        return mosaic_img, None

    def augment_mixup(self, image1, image2, boxes1=None, boxes2=None, alpha=0.5):
        """
        Mixup two images.
        """
        lam = np.random.beta(alpha, alpha)

        mixed_image = (lam * image1 + (1 - lam) * image2).astype(np.uint8)

        mixed_boxes = None
        if boxes1 is not None and boxes2 is not None:
            mixed_boxes = np.vstack([boxes1, boxes2])

        return mixed_image, mixed_boxes

    def __call__(self, image, boxes=None, labels=None):
        """
        Apply full augmentation pipeline.
        """
        image = image.copy()

        if np.random.random() < 0.5:
            image = self.augment_hsv(image)

        if np.random.random() < 0.3:
            image, boxes = self.augment_perspective(image, boxes)

        if np.random.random() < 0.5:
            image, boxes = self.augment_rotation(image, boxes)

        if np.random.random() < 0.5:
            image, boxes = self.augment_flip(image, boxes)

        if np.random.random() < 0.3:
            image, boxes = self.augment_translate(image, boxes)

        if np.random.random() < 0.3:
            image, boxes = self.augment_scale(image, boxes)

        return image, boxes, labels


class DatasetAugmenter:
    """
    Dataset-level augmentation with YOLO format support.
    """
    def __init__(self, input_dir, output_dir, cfg=None):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.augmenter = DataAugmenter(cfg)

        self.train_img_dir = os.path.join(input_dir, 'train', 'images')
        self.train_label_dir = os.path.join(input_dir, 'train', 'labels')
        self.val_img_dir = os.path.join(input_dir, 'val', 'images')
        self.val_label_dir = os.path.join(input_dir, 'val', 'labels')

        os.makedirs(os.path.join(output_dir, 'train', 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'train', 'labels'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'val', 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'val', 'labels'), exist_ok=True)

    def parse_yolo_label(self, label_path, img_width, img_height):
        """
        Parse YOLO format label.
        Returns list of boxes [x1, y1, x2, y2] and labels.
        """
        boxes = []
        labels = []

        if not os.path.exists(label_path):
            return boxes, labels

        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:5])

                    x1 = (cx - w / 2) * img_width
                    y1 = (cy - h / 2) * img_height
                    x2 = (cx + w / 2) * img_width
                    y2 = (cy + h / 2) * img_height

                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls)

        return boxes, labels

    def save_yolo_label(self, boxes, labels, output_path, img_width, img_height):
        """
        Save boxes and labels in YOLO format.
        """
        with open(output_path, 'w') as f:
            for box, label in zip(boxes, labels):
                x1, y1, x2, y2 = box

                cx = ((x1 + x2) / 2) / img_width
                cy = ((y1 + y2) / 2) / img_height
                w = (x2 - x1) / img_width
                h = (y2 - y1) / img_height

                cx = np.clip(cx, 0, 1)
                cy = np.clip(cy, 0, 1)
                w = np.clip(w, 0, 1)
                h = np.clip(h, 0, 1)

                f.write(f"{label} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    def augment_dataset(self, augmentation_factor=3, split='train'):
        """
        Augment dataset with specified factor.
        """
        if split == 'train':
            img_dir = self.train_img_dir
            label_dir = self.train_label_dir
        else:
            img_dir = self.val_img_dir
            label_dir = self.val_label_dir

        output_img_dir = os.path.join(self.output_dir, split, 'images')
        output_label_dir = os.path.join(self.output_dir, split, 'labels')

        os.makedirs(output_img_dir, exist_ok=True)
        os.makedirs(output_label_dir, exist_ok=True)

        image_files = [f for f in os.listdir(img_dir)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        print(f"Augmenting {len(image_files)} images from {split} set...")

        augmented_count = 0

        for img_file in tqdm(image_files):
            img_path = os.path.join(img_dir, img_file)
            label_path = os.path.join(label_dir, img_file.replace('.jpg', '.txt')
                                     .replace('.jpeg', '.txt')
                                     .replace('.png', '.txt'))

            image = cv2.imread(img_path)
            if image is None:
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            h, w = image.shape[:2]
            boxes, labels = self.parse_yolo_label(label_path, w, h)

            base_name = os.path.splitext(img_file)[0]

            aug_img, aug_boxes, aug_labels = self.augmenter(image.copy(), boxes.copy(), labels)

            aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
            aug_img_path = os.path.join(output_img_dir, f"{base_name}_aug0.jpg")
            cv2.imwrite(aug_img_path, aug_img_bgr)

            if len(aug_boxes) > 0:
                aug_label_path = os.path.join(output_label_dir, f"{base_name}_aug0.txt")
                self.save_yolo_label(aug_boxes, aug_labels, aug_label_path, w, h)

            augmented_count += 1

            for aug_idx in range(1, augmentation_factor):
                aug_img, aug_boxes, aug_labels = self.augmenter(image.copy(), boxes.copy(), labels)

                aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                aug_img_path = os.path.join(output_img_dir, f"{base_name}_aug{aug_idx}.jpg")
                cv2.imwrite(aug_img_path, aug_img_bgr)

                if len(aug_boxes) > 0:
                    aug_label_path = os.path.join(output_label_dir, f"{base_name}_aug{aug_idx}.txt")
                    self.save_yolo_label(aug_boxes, aug_labels, aug_label_path, w, h)

                augmented_count += 1

            shutil.copy(img_path, os.path.join(output_img_dir, img_file))
            if os.path.exists(label_path):
                shutil.copy(label_path, os.path.join(output_label_dir, os.path.basename(label_path)))

        print(f"Generated {augmented_count} augmented images for {split} set")
        return augmented_count


def create_dataset_augmenter(input_dir, output_dir, cfg=None):
    """
    Factory function to create dataset augmenter.
    """
    return DatasetAugmenter(input_dir, output_dir, cfg)


def augment_directory(input_dir, output_dir, factor=3, cfg=None):
    """
    Convenience function to augment a directory of images.
    """
    augmenter = DatasetAugmenter(input_dir, output_dir, cfg)

    augmenter.augment_dataset(augmentation_factor=factor, split='train')
    augmenter.augment_dataset(augmentation_factor=factor, split='val')

    print(f"Augmentation complete. Output saved to {output_dir}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Augment honeysuckle disease dataset')
    parser.add_argument('--input', '-i', required=True, help='Input dataset directory')
    parser.add_argument('--output', '-o', required=True, help='Output dataset directory')
    parser.add_argument('--factor', '-f', type=int, default=3, help='Augmentation factor')
    parser.add_argument('--config', '-c', default=None, help='Augmentation config file')

    args = parser.parse_args()

    cfg = None
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            cfg = yaml.safe_load(f).get('augmentation')

    augment_directory(args.input, args.output, args.factor, cfg)
