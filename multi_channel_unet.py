"""
Multi-Channel U-Net for Instance Line Segmentation
Outputs 10 channels, each representing a potential line instance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Double Convolution: (Conv -> BN -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class MultiChannelUNet(nn.Module):
    """
    U-Net architecture for multi-channel instance segmentation

    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        num_instances: Number of output instance channels (default: 10)
        base_channels: Base number of channels in first layer (default: 64)
    """
    def __init__(self, in_channels=3, num_instances=10, base_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.num_instances = num_instances

        # Encoder
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        # Decoder
        self.up1 = Up(base_channels * 16, base_channels * 8)
        self.up2 = Up(base_channels * 8, base_channels * 4)
        self.up3 = Up(base_channels * 4, base_channels * 2)
        self.up4 = Up(base_channels * 2, base_channels)

        # Output layer - one channel per instance
        self.outc = nn.Conv2d(base_channels, num_instances, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Output
        logits = self.outc(x)
        return logits  # Shape: (B, num_instances, H, W)

    def predict(self, x, threshold=0.5):
        """
        Inference with sigmoid activation and thresholding

        Args:
            x: Input tensor (B, C, H, W)
            threshold: Confidence threshold for binary masks

        Returns:
            masks: Binary masks (B, num_instances, H, W)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            masks = (probs > threshold).float()
            return masks


class MultiChannelAttentionUNet(nn.Module):
    """
    U-Net with Attention Gates for multi-channel instance segmentation
    Better feature selection through attention mechanism
    """
    def __init__(self, in_channels=3, num_instances=10, base_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.num_instances = num_instances

        # Encoder
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        # Attention gates
        self.att1 = AttentionGate(base_channels * 8, base_channels * 16, base_channels * 8)
        self.att2 = AttentionGate(base_channels * 4, base_channels * 8, base_channels * 4)
        self.att3 = AttentionGate(base_channels * 2, base_channels * 4, base_channels * 2)
        self.att4 = AttentionGate(base_channels, base_channels * 2, base_channels)

        # Decoder
        self.up1 = UpWithAttention(base_channels * 16, base_channels * 8)
        self.up2 = UpWithAttention(base_channels * 8, base_channels * 4)
        self.up3 = UpWithAttention(base_channels * 4, base_channels * 2)
        self.up4 = UpWithAttention(base_channels * 2, base_channels)

        # Output
        self.outc = nn.Conv2d(base_channels, num_instances, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with attention-gated skip connections
        x4_att = self.att1(x4, x5)
        x = self.up1(x5, x4_att)

        x3_att = self.att2(x3, x)
        x = self.up2(x, x3_att)

        x2_att = self.att3(x2, x)
        x = self.up3(x, x2_att)

        x1_att = self.att4(x1, x)
        x = self.up4(x, x1_att)

        # Output
        logits = self.outc(x)
        return logits

    def predict(self, x, threshold=0.5):
        """Inference with sigmoid activation and thresholding"""
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            masks = (probs > threshold).float()
            return masks


class AttentionGate(nn.Module):
    """
    Attention Gate module
    Highlights relevant features from skip connections
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        Args:
            g: Gating signal from decoder (lower resolution)
            x: Skip connection from encoder (higher resolution)
        """
        # Upsample g to match x dimensions if needed
        if g.size()[2:] != x.size()[2:]:
            g = F.interpolate(g, size=x.size()[2:], mode='bilinear', align_corners=False)

        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi  # Element-wise multiplication


class UpWithAttention(nn.Module):
    """Upscaling with double conv (for attention U-Net)"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        # Concatenate (x2 already processed by attention gate)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


if __name__ == "__main__":
    # Test the models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test standard U-Net
    print("Testing MultiChannelUNet...")
    model = MultiChannelUNet(in_channels=3, num_instances=10, base_channels=64).to(device)
    x = torch.randn(2, 3, 512, 512).to(device)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Test attention U-Net
    print("\nTesting MultiChannelAttentionUNet...")
    model_att = MultiChannelAttentionUNet(in_channels=3, num_instances=10, base_channels=64).to(device)
    output_att = model_att(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_att.shape}")
    print(f"Parameters: {sum(p.numel() for p in model_att.parameters()) / 1e6:.2f}M")

    # Test prediction
    print("\nTesting prediction...")
    masks = model.predict(x, threshold=0.5)
    print(f"Predicted masks shape: {masks.shape}")
    print(f"Unique values: {torch.unique(masks)}")
