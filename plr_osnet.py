
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchreid import models


class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_out = self.conv1(x_cat)
        return x * self.sigmoid(x_out)


class PLRSharedBackbone(nn.Module):
    """Shared backbone with attention mechanisms for PLR OSNet"""
    def __init__(self, in_channels=3, channels=[64, 256, 384, 512], conv1_KSize=7, attention=True):
        super(PLRSharedBackbone, self).__init__()

        # Initial convolution
        self.conv1 = nn.Conv2d(
            in_channels, channels[0], conv1_KSize, stride=2, padding=conv1_KSize//2, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels[0])
        self.relu = nn.ReLU(inplace=True)

        # Attention modules
        self.attention = attention
        if attention:
            self.cam1 = ChannelAttention(channels[0])
            self.sam1 = SpatialAttention()

        # OSBlocks with attention
        self.os_block1 = models.osnet.OSBlock(channels[0], channels[1], IN=True)
        if attention:
            self.cam2 = ChannelAttention(channels[1])
            self.sam2 = SpatialAttention()

        self.os_block2 = models.osnet.OSBlock(channels[1], channels[2], IN=True)
        if attention:
            self.cam3 = ChannelAttention(channels[2])
            self.sam3 = SpatialAttention()

        self.os_block3 = models.osnet.OSBlock(channels[2], channels[3], IN=True)
        if attention:
            self.cam4 = ChannelAttention(channels[3])
            self.sam4 = SpatialAttention()

        self.conv2 = nn.Conv2d(channels[3], channels[3], 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels[3])

        # Global max pooling for global features
        self.global_pool = nn.AdaptiveMaxPool2d((1, 1))

        # Local feature pooling - divide feature map into horizontal stripes
        self.local_pool = nn.AdaptiveAvgPool2d((4, 1))  # 4 horizontal stripes

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        if self.attention:
            x = self.cam1(x)
            x = self.sam1(x)

        x = self.os_block1(x)
        if self.attention:
            x = self.cam2(x)
            x = self.sam2(x)

        x = F.max_pool2d(x, 2, stride=2)

        x = self.os_block2(x)
        if self.attention:
            x = self.cam3(x)
            x = self.sam3(x)

        x = F.max_pool2d(x, 2, stride=2)

        x = self.os_block3(x)
        if self.attention:
            x = self.cam4(x)
            x = self.sam4(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        # Global branch: Global max pooling
        global_features = self.global_pool(x)

        # Local branch: Local average pooling (horizontal stripes)
        local_features = self.local_pool(x)  # Shape: (B, C, 4, 1)

        return global_features, local_features


class PLROsnet(nn.Module):
    """Part Level Resolution OSNet with 2-way branching"""
    def __init__(self, in_channels=3, channels=[64, 256, 384, 512], conv1_KSize=7, num_features=512, attention=True):
        super(PLROsnet, self).__init__()

        # Shared backbone with attention mechanisms
        self.backbone = PLRSharedBackbone(
            in_channels=in_channels,
            channels=channels,
            conv1_KSize=conv1_KSize,
            attention=attention
        )

        # Global branch processing
        self.global_conv = nn.Conv2d(channels[3], num_features, 1, bias=False)
        self.global_bn = nn.BatchNorm2d(num_features)

        # Local branch processing - process each of the 4 stripes
        self.local_conv = nn.Conv2d(channels[3], num_features, 1, bias=False)
        self.local_bn = nn.BatchNorm2d(num_features)

        self.num_features = num_features

        self._init_params()

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_avg', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Extract features from shared backbone
        global_features, local_features = self.backbone(x)

        # Process global branch
        global_features = self.global_conv(global_features)
        global_features = self.global_bn(global_features)
        global_features = F.relu(global_features)

        # Process local branch
        local_features = self.local_conv(local_features)
        local_features = self.local_bn(local_features)
        local_features = F.relu(local_features)

        # Flatten global features
        global_features = global_features.view(global_features.size(0), -1)

        # Flatten local features: (B, C, 4, 1) -> (B, C*4)
        local_features = local_features.view(local_features.size(0), -1)

        # Concatenate global and local features
        combined_features = torch.cat([global_features, local_features], dim=1)

        # L2 normalization
        combined_features = F.normalize(combined_features, p=2, dim=1)

        return combined_features


def init_pretrained_weights(model, key=''):
    """
    Initialize model with pretrained weights.
    The keys could be 'imagenet' or 'market1501'
    """
    import os
    import gdown
    from collections import OrderedDict

    def _get_torch_home():
        ENV_TORCH_HOME = 'TORCH_HOME'
        ENV_XDG_CACHE_HOME = 'XDG_CACHE_HOME'
        DEFAULT_CACHE_DIR = '~/.cache'
        torch_home = os.path.expanduser(
            os.getenv(
                ENV_TORCH_HOME,
                os.path.join(
                    os.getenv(ENV_XDG_CACHE_HOME, DEFAULT_CACHE_DIR), 'torch'
                )
            )
        )
        return torch_home

    torch_home = _get_torch_home()
    model_dir = os.path.join(torch_home, 'checkpoints')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # Download PLR OSNet weights (this is a placeholder - in practice you'd have the actual URL)
    # For now, we'll initialize with random weights
    print("Initializing PLR OSNet with random weights. In a real implementation, you would load pretrained weights here.")
    pass


def plr_osnet_x1_0(num_classes=1000, pretrained=True, **kwargs):
    """PLR OSNet x1.0"""
    model = PLROsnet(
        in_channels=3,
        channels=[64, 256, 384, 512],
        conv1_KSize=7,
        num_features=512,
        attention=True
    )
    if pretrained:
        init_pretrained_weights(model)
    return model