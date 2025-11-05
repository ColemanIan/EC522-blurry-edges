"""
This script defines a U-Net model architecture.
The code is adapted from the Pytorch-UNet repository by milesial:
https://github.com/milesial/Pytorch-UNet/tree/master

U-Net is a convolutional neural network architecture that was originally developed for
biomedical image segmentation. Its characteristic U-shape, consisting of a contracting
path (encoder) and an expansive path (decoder) with skip connections, makes it very
effective for tasks that require precise localization, such as semantic segmentation
and, in this case, potentially depth completion or refinement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    A block consisting of two consecutive convolutional layers, each followed by
    Batch Normalization and a ReLU activation function. This is a fundamental
    building block of the U-Net architecture.

    (convolution => [BN] => ReLU) * 2
    """

    def __init__(self, in_channels, out_channels, mid_channels=None):
        """
        Initializes the DoubleConv block.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            mid_channels (int, optional): Number of channels in the intermediate
                                          convolutional layer. If None, defaults to
                                          out_channels.
        """
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """Forward pass through the DoubleConv block."""
        return self.double_conv(x)


class Down(nn.Module):
    """
    Downscaling block used in the contracting path (encoder) of the U-Net.
    It consists of a max pooling layer to halve the spatial dimensions, followed
    by a DoubleConv block.
    """

    def __init__(self, in_channels, out_channels):
        """
        Initializes the Down block.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels for the DoubleConv block.
        """
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        """Forward pass through the Down block."""
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upscaling block used in the expansive path (decoder) of the U-Net.
    It first upsamples the feature map and then concatenates it with the
    corresponding feature map from the contracting path (skip connection).
    This is followed by a DoubleConv block.
    """

    def __init__(self, in_channels, out_channels, bilinear=True):
        """
        Initializes the Up block.

        Args:
            in_channels (int): Number of input channels from the previous layer in the decoder.
            out_channels (int): Number of output channels.
            bilinear (bool): If True, use bilinear upsampling. If False, use a learned
                             transposed convolution. Bilinear is often faster but transposed
                             convolutions can be more expressive.
        """
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # The input to the convolution will be the concatenated feature maps.
            # The in_channels for DoubleConv is the sum of channels from the skip
            # connection and the upsampled feature map.
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        Forward pass through the Up block.

        Args:
            x1 (torch.Tensor): The feature map from the previous layer in the expansive path.
            x2 (torch.Tensor): The corresponding feature map from the contracting path (skip connection).

        Returns:
            torch.Tensor: The output feature map.
        """
        x1 = self.up(x1)
        # input is CHW (Channels, Height, Width)
        # The skip connection feature map (x2) might have slightly different spatial
        # dimensions than the upsampled feature map (x1) due to integer division in pooling.
        # We need to pad x1 to match the dimensions of x2 before concatenation.
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # Concatenate the upsampled feature map with the skip connection feature map.
        # This is the key feature of the U-Net, allowing the decoder to access
        # high-resolution features from the encoder.
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """
    The final output layer of the U-Net. It uses a 1x1 convolution to map the
    feature channels from the last decoder block to the desired number of output classes.
    """
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        """Forward pass through the output convolution."""
        return self.conv(x)

class UNet(nn.Module):
    """
    The main U-Net model class. It assembles the encoder (Down blocks),
    decoder (Up blocks), and skip connections.
    """
    def __init__(self, n_channels=1, n_classes=1, bilinear=False):
        """
        Initializes the U-Net model.

        Args:
            n_channels (int): Number of channels in the input image.
            n_classes (int): Number of classes for the output segmentation map.
            bilinear (bool): Whether to use bilinear upsampling in the decoder.
        """
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # --- Encoder (Contracting Path) ---
        self.inc = (DoubleConv(n_channels, 64))
        self.down1 = (Down(64, 128))
        self.down2 = (Down(128, 256))
        self.down3 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4 = (Down(512, 1024 // factor))
        
        # --- Decoder (Expansive Path) ---
        self.up1 = (Up(1024, 512 // factor, bilinear))
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.up4 = (Up(128, 64, bilinear))
        
        # --- Output Layer ---
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        """
        Forward pass through the entire U-Net.
        The comments show example tensor shapes for a hypothetical input.
        """
        # --- Encoder ---
        x1 = self.inc(x)       # [B, 64, H, W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        x5 = self.down4(x4)    # [B, 1024, H/16, W/16]
        
        # --- Decoder with Skip Connections ---
        x = self.up1(x5, x4)   # [B, 512, H/8, W/8]
        x = self.up2(x, x3)    # [B, 256, H/4, W/4]
        x = self.up3(x, x2)    # [B, 128, H/2, W/2]
        x = self.up4(x, x1)    # [B, 64, H, W]
        
        # --- Output ---
        logits = self.outc(x)  # [B, n_classes, H, W]
        return logits

    def use_checkpointing(self):
        """
        Enables gradient checkpointing for the model.
        Checkpointing is a technique to reduce memory usage during training by trading
        it for a bit more computation. Instead of storing all intermediate activations
        for the backward pass, it recomputes them. This is very useful for training
        large models or on GPUs with limited memory.
        """
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)