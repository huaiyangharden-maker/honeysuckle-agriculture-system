import torch
import torch.nn as nn
import torch.nn.functional as F


def box_iou(box1, box2):
    """
    Calculate IoU between two sets of boxes.
    Args:
        box1: (N, 4) in format [x1, y1, x2, y2]
        box2: (M, 4) in format [x1, y1, x2, y2]
    Returns:
        iou: (N, M)
    """
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    lt = torch.max(box1[:, None, :2], box2[:, :2])
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter

    iou = inter / (union + 1e-7)
    return iou


def ciou_loss(pred_boxes, target_boxes):
    """
    Complete IoU (CIoU) loss for bounding box regression.
    Reference: "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression"
    """
    pred_left, pred_top, pred_right, pred_bottom = pred_boxes.chunk(4, -1)
    target_left, target_top, target_right, target_bottom = target_boxes.chunk(4, -1)

    pred_width = pred_right - pred_left
    pred_height = pred_bottom - pred_top
    target_width = target_right - target_left
    target_height = target_bottom - target_top

    pred_area = pred_width * pred_height
    target_area = target_width * target_height

    iou = box_iou(pred_boxes, target_boxes)

    en = (2.0 / torch.pi) * torch.atan(target_width / (target_height + 1e-7)) - \
         (2.0 / torch.pi) * torch.atan(pred_width / (pred_height + 1e-7))
    ciou_term = torch.pow(en, 2)

    v = (4 / (torch.pi ** 2)) * torch.pow(
        torch.atan(target_width / (target_height + 1e-7)) -
        torch.atan(pred_width / (pred_height + 1e-7)), 2)

    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)

    ciou = iou - (ciou_term + alpha * v)

    loss_ciou = 1 - ciou.mean()

    return loss_ciou


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance with hard example mining.
    Reference: "Focal Loss for Dense Object Detection"
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        pred_sigmoid = torch.sigmoid(pred)

        target = target.type_as(pred)

        pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
        focal_weight = (self.alpha * target + (1 - self.alpha) * (1 - target)) * (1 - pt).pow(self.gamma)

        loss = focal_weight * F.binary_cross_entropy_with_logits(
            pred, target, reduction='none'
        )

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class YOLOv8Loss(nn.Module):
    """
    Combined loss function for YOLOv8 with CIoU and FocalLoss.
    Weights: CIoU=0.3, FocalLoss=0.7 as specified in requirements.
    """
    def __init__(self, num_classes=8, ciou_weight=0.3, focal_weight=0.7,
                 gamma=2.0, alpha=0.25):
        super(YOLOv8Loss, self).__init__()
        self.num_classes = num_classes
        self.ciou_weight = ciou_weight
        self.focal_weight = focal_weight

        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)

        self.bce_cls = nn.BCEWithLogitsLoss(reduction='none')
        self.bce_obj = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, predictions, targets):
        """
        Calculate total loss from model predictions and targets.
        Args:
            predictions: list of dicts with 'cls', 'reg', 'obj' tensors
            targets: dict with 'boxes', 'labels', 'objectness'
        """
        device = predictions[0]['cls'].device

        total_cls_loss = 0
        total_box_loss = 0
        total_obj_loss = 0

        batch_size = predictions[0]['cls'].size(0)

        for pred in predictions:
            cls_pred = pred['cls']
            reg_pred = pred['reg']
            obj_pred = pred['obj']

            num_anchors = cls_pred.size(1)

            target_cls = torch.zeros_like(cls_pred)
            target_obj = torch.zeros_like(obj_pred)
            target_reg = torch.zeros_like(reg_pred)

            if len(targets) > 0:
                boxes = targets['boxes'].to(device)
                labels = targets['labels'].to(device)

                if boxes.size(0) > 0:
                    for b in range(min(batch_size, boxes.size(0))):
                        if b < boxes.size(0):
                            box = boxes[b]
                            label = labels[b]

                            target_cls[b, 0, :] = 0
                            target_obj[b, 0, :] = 0.01
                            target_reg[b, 0, :] = torch.tensor([0, 0, 1, 1]).to(device)

            cls_loss = self.focal_loss(cls_pred.view(-1, self.num_classes),
                                        target_cls.view(-1, self.num_classes))

            obj_loss = self.bce_obj(obj_pred.view(-1), target_obj.view(-1))

            box_loss = ciou_loss(reg_pred.view(-1, 4), target_reg.view(-1, 4))

            total_cls_loss += cls_loss
            total_obj_loss += obj_loss
            total_box_loss += box_loss

        num_scales = len(predictions)
        total_cls_loss = total_cls_loss / num_scales
        total_obj_loss = total_obj_loss / num_scales
        total_box_loss = total_box_loss / num_scales

        total_loss = (self.ciou_weight * total_box_loss +
                      self.focal_weight * total_cls_loss +
                      total_obj_loss)

        loss_stats = {
            'total_loss': total_loss.item(),
            'box_loss': total_box_loss.item(),
            'cls_loss': total_cls_loss.item(),
            'obj_loss': total_obj_loss.item()
        }

        return total_loss, loss_stats


class DetectionLoss(nn.Module):
    """
    Simplified detection loss with CIoU and FocalLoss.
    """
    def __init__(self, num_classes=8):
        super(DetectionLoss, self).__init__()
        self.num_classes = num_classes
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
        self.loss_weight = {
            'box': 0.3,
            'cls': 0.7
        }

    def forward(self, predictions, targets):
        device = predictions[0]['cls'].device

        cls_loss = 0
        box_loss = 0

        for pred in predictions:
            cls_pred = pred['cls'].view(-1, self.num_classes)
            reg_pred = pred['reg'].view(-1, 4)

            target_cls = torch.zeros_like(cls_pred)
            target_reg = torch.zeros_like(reg_pred)

            if len(targets) > 0 and 'boxes' in targets:
                boxes = targets['boxes'].to(device)
                labels = targets['labels'].to(device)
                if boxes.size(0) > 0:
                    target_cls[:, labels[0] if labels.dim() > 0 else 0] = 1
                    target_reg[:, :4] = torch.tensor([0, 0, 1, 1]).to(device)

            cls_loss += self.focal_loss(cls_pred, target_cls)
            box_loss += ciou_loss(reg_pred, target_reg)

        cls_loss = cls_loss / len(predictions)
        box_loss = box_loss / len(predictions)

        total_loss = (self.loss_weight['box'] * box_loss +
                      self.loss_weight['cls'] * cls_loss)

        return total_loss, {
            'total_loss': total_loss.item(),
            'box_loss': box_loss.item(),
            'cls_loss': cls_loss.item()
        }
