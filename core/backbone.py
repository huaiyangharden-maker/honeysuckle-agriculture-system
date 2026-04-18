import torch
import torch.nn as nn
import torch.nn.functional as F


class SEAttention(nn.Module):
    """
    Squeeze-and-Excitation (SE) channel attention module.
    Implements channel-wise attention mechanism with compression ratio r=16.
    Reference: "Squeeze-and-Excitation Networks" (Hu et al., 2018)
    """
    def __init__(self, channels, reduction=16):
        super(SEAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class InvertedResidual(nn.Module):
    """
    MobileNetV2 inverted residual block with SE attention.
    Expansion factor t, kernel size k, stride s.
    """
    def __init__(self, inp, oup, stride, expand_ratio, reduction=16):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        layers = []

        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])

        layers.extend([
            nn.DepthwiseConv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            SEAttention(hidden_dim, reduction),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2SE(nn.Module):
    """
    MobileNetV2 backbone with SE attention module integrated.
    Produces multi-scale features P3, P4, P5 for YOLOv8 detection head.
    """
    def __init__(self, num_classes=8, width_mult=1.0, dropout=0.2):
        super(MobileNetV2SE, self).__init__()
        self.dropout = dropout

        input_channel = 32
        last_channel = 1280

        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * max(1.0, width_mult))

        features = [nn.Sequential(
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
        )]

        for t, c, n, s in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(
                    input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel

        features.append(nn.Sequential(
            nn.Conv2d(input_channel, self.last_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.last_channel),
            nn.ReLU6(inplace=True),
        ))

        self.features = nn.Sequential(*features)

        self._initialize_weights()

        self.out_channels = {
            'P3': 24,
            'P4': 32,
            'P5': 320
        }

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        outputs = {}

        x = self.features[0](x)
        x = self.features[1](x)

        c3_idx = 3
        c4_idx = 6
        c5_idx = 14

        for i in range(2, 15):
            x = self.features[i](x)
            if i == c3_idx:
                outputs['P3'] = x
            elif i == c4_idx:
                outputs['P4'] = x
            elif i == c5_idx:
                outputs['P5'] = x

        if 'P5' not in outputs:
            outputs['P5'] = x

        return outputs


class C3WithSE(nn.Module):
    """
    C3 module with SE attention for enhanced feature extraction.
    Used in YOLOv8 neck for multi-scale feature fusion.
    """
    def __init__(self, in_channels, out_channels, n=1, shortcut=False, reduction=16):
        super(C3WithSE, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, 1, 1)
        self.bn1 = nn.BatchNorm2d(in_channels // 2)
        self.act1 = nn.SiLU(inplace=True)

        self.conv2 = nn.Conv2d(in_channels, in_channels // 2, 1, 1)
        self.bn2 = nn.BatchNorm2d(in_channels // 2)
        self.act2 = nn.SiLU(inplace=True)

        self.conv3 = nn.Conv2d(in_channels, out_channels, 1, 1)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.act3 = nn.SiLU(inplace=True)

        self.se = SEAttention(out_channels, reduction)

        self.m = nn.Sequential(*[
            Bottleneck(in_channels // 2, in_channels // 2, shortcut, reduction)
            for _ in range(n)
        ])

    def forward(self, x):
        x1 = self.act1(self.bn1(self.conv1(x)))
        x1 = self.m(x1)
        x1 = self.act2(self.bn2(self.conv2(x1)))
        x1 = self.act3(self.bn3(self.conv3(x1)))
        x1 = self.se(x1)
        return x1


class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut=True, reduction=16):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.SiLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.SiLU(inplace=True)

        self.se = SEAttention(out_channels, reduction)

        self.shortcut = shortcut and in_channels == out_channels

    def forward(self, x):
        identity = x
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        out = self.se(out)

        if self.shortcut:
            out += identity
        return out


def build_mobilenetv2_se(cfg=None):
    """
    Build MobileNetV2-SE model from configuration.
    """
    if cfg is None:
        cfg = {
            'num_classes': 8,
            'width_mult': 1.0,
            'dropout': 0.2
        }

    model = MobileNetV2SE(
        num_classes=cfg.get('num_classes', 8),
        width_mult=cfg.get('width_mult', 1.0),
        dropout=cfg.get('dropout', 0.2)
    )
    return model
