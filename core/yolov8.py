import torch
import torch.nn as nn
import torch.nn.functional as F
from core.backbone import MobileNetV2SE, C3WithSE


class AdaptiveWeightedFusion(nn.Module):
    """
    Adaptive weighted feature fusion module.
    Dynamically learns optimal fusion weights for multi-scale features.
    """
    def __init__(self, in_channels_list):
        super(AdaptiveWeightedFusion, self).__init__()
        self.num_scales = len(in_channels_list)
        self.weights = nn.Parameter(torch.ones(self.num_scales) / self.num_scales)

    def forward(self, features):
        """
        Args:
            features: list of tensors from different scales
        Returns:
            fused: single tensor after weighted fusion
        """
        weights = F.softmax(self.weights, dim=0)
        fused = torch.zeros_like(features[0])

        for i, feat in enumerate(features):
            fused += weights[i] * feat

        return fused


class YOLOv8Neck(nn.Module):
    """
    YOLOv8 PANet-style neck with adaptive weighted fusion.
    Implements multi-scale feature fusion with small object detection branch.
    """
    def __init__(self, in_channels_list=[24, 32, 320], small_object_channels=64):
        super(YOLOv8Neck, self).__init__()

        self.reduce_layers = nn.ModuleList([
            nn.Conv2d(in_ch, 256, 1, 1) for in_ch in in_channels_list
        ])

        self.c3_top_down = nn.ModuleList([
            C3WithSE(256, 256, n=1) for _ in range(3)
        ])

        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        self.c3_fusion = nn.ModuleList([
            C3WithSE(512, 256, n=1) for _ in range(3)
        ])

        self.downsample = nn.MaxPool2d(2, 2)

        self.c3_bottom_up = nn.ModuleList([
            C3WithSE(256, 256, n=1) for _ in range(3)
        ])

        self.small_object_branch = nn.Sequential(
            nn.Conv2d(256, small_object_channels, 3, 1, 1),
            nn.BatchNorm2d(small_object_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(small_object_channels, 256, 1, 1),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )

        self.adaptive_fusion = AdaptiveWeightedFusion([256, 256, 256])

        self.out_channels = {
            'P3': 256,
            'P4': 256,
            'P5': 256,
            'small': 256
        }

    def forward(self, features_dict):
        P3 = features_dict['P3']
        P4 = features_dict['P4']
        P5 = features_dict['P5']

        p5_reduced = self.reduce_layers[2](P5)
        p4_reduced = self.reduce_layers[1](P4)
        p3_reduced = self.reduce_layers[0](P3)

        p5_up = self.upsample(p5_reduced)
        p4_fused = torch.cat([p5_up, p4_reduced], dim=1)
        p4_fused = self.c3_fusion[0](p4_fused)

        p4_up = self.upsample(p4_fused)
        p3_fused = torch.cat([p4_up, p3_reduced], dim=1)
        p3_out = self.c3_top_down[0](p3_fused)

        p3_down = self.downsample(p3_out)
        p4_out = torch.cat([p3_down, p4_fused], dim=1)
        p4_out = self.c3_bottom_up[0](p4_out)

        p4_down = self.downsample(p4_out)
        p5_out = torch.cat([p4_down, p5_reduced], dim=1)
        p5_out = self.c3_top_down[1](p5_out)

        small_obj_feat = self.small_object_branch(p3_out)

        return {
            'P3': p3_out,
            'P4': p4_out,
            'P5': p5_out,
            'small': small_obj_feat
        }


class YOLOv8Head(nn.Module):
    """
    YOLOv8 detection head with separate branches for objectness,
    classification, and bounding box regression.
    """
    def __init__(self, num_classes=8, in_channels=256, num_anchors=1):
        super(YOLOv8Head, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        self.cls_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, 1, 1),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(in_channels, num_classes, 1, 1),
            ) for _ in range(3)
        ])

        self.reg_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, 1, 1),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(in_channels, 4, 1, 1),
            ) for _ in range(3)
        ])

        self.obj_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, 1, 1),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(in_channels, 1, 1, 1),
            ) for _ in range(3)
        ])

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features_dict):
        outputs = []

        for i, (scale_name, feat) in enumerate(features_dict.items()):
            if scale_name == 'small':
                continue

            cls_out = self.cls_convs[i](feat)
            reg_out = self.reg_convs[i](feat)
            obj_out = self.obj_convs[i](feat)

            batch_size = feat.size(0)
            cls_out = cls_out.view(batch_size, self.num_classes, -1).permute(0, 2, 1)
            reg_out = reg_out.view(batch_size, 4, -1).permute(0, 2, 1)
            obj_out = obj_out.view(batch_size, 1, -1).permute(0, 2, 1)

            outputs.append({
                'cls': cls_out,
                'reg': reg_out,
                'obj': obj_out
            })

        return outputs


class YOLOv8Detector(nn.Module):
    """
    Complete YOLOv8 detector with MobileNetV2-SE backbone,
    PANet neck, and detection head.
    """
    def __init__(self, num_classes=8, cfg=None):
        super(YOLOv8Detector, self).__init__()
        self.num_classes = num_classes

        if cfg is None:
            cfg = {
                'backbone': {
                    'num_classes': num_classes,
                    'width_mult': 1.0,
                    'dropout': 0.2
                }
            }

        self.backbone = MobileNetV2SE(
            num_classes=cfg.get('backbone', {}).get('num_classes', num_classes),
            width_mult=cfg.get('backbone', {}).get('width_mult', 1.0),
            dropout=cfg.get('backbone', {}).get('dropout', 0.2)
        )

        self.neck = YOLOv8Neck(
            in_channels_list=[24, 32, 320],
            small_object_channels=64
        )

        self.head = YOLOv8Head(
            num_classes=num_classes,
            in_channels=256
        )

        self.strides = [8, 16, 32]
        self.num_classes = num_classes

    def forward(self, x):
        backbone_features = self.backbone(x)

        neck_features = self.neck(backbone_features)

        head_outputs = self.head(neck_features)

        return head_outputs

    def inference(self, x, img_size=640):
        """
        Inference mode with optimized post-processing.
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)

            predictions = []
            for output in outputs:
                cls_pred = torch.sigmoid(output['cls'])
                obj_pred = torch.sigmoid(output['obj'])
                reg_pred = output['reg']

                scores, indices = torch.max(cls_pred, dim=-1)
                scores = scores * obj_pred.squeeze(-1)

                predictions.append({
                    'scores': scores,
                    'cls': indices,
                    'boxes': reg_pred
                })

        return predictions


def build_yolov8(cfg=None):
    """
    Build YOLOv8 detector from configuration.
    """
    if cfg is None:
        cfg = {
            'num_classes': 8,
            'backbone': {
                'num_classes': 8,
                'width_mult': 1.0,
                'dropout': 0.2
            }
        }

    model = YOLOv8Detector(
        num_classes=cfg.get('num_classes', 8),
        cfg=cfg
    )
    return model
