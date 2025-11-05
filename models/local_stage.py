"""
This script defines the local stage of the Blurry-Edges model.
The local stage is a Convolutional Neural Network (CNN), specifically a ResNet-like
architecture, that processes a single image patch and outputs an initial estimate
of the 10 parameters describing the blurry edge within that patch.
"""
import torch
import torch.nn as nn

class Smish(nn.Module):
    """
    Implementation of the Smish activation function.
    Smish is a self-gated activation function defined as: f(x) = x * tanh(ln(1 + sigmoid(x))).
    It is designed to be smooth and non-monotonic, which can sometimes help with
    gradient flow and model performance compared to standard activations like ReLU.
    """
    def forward(self, x):
        return x * torch.tanh(torch.log(1 + torch.sigmoid(x)))

class ResidualBlock(nn.Module):
    """
    A standard residual block, as seen in ResNet architectures.
    It consists of two convolutional layers. The key feature is the "skip connection"
    (or "shortcut connection"), where the input to the block is added to the output
    of the convolutional layers. This helps to mitigate the vanishing gradient problem
    in very deep networks, allowing for easier training.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, downsample=None):
        """
        Initializes the ResidualBlock.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (int): Kernel size for the first convolution.
            stride (int): Stride for the first convolution.
            padding (int): Padding for the first convolution.
            downsample (nn.Module, optional): A layer to downsample the input (residual)
                                              if the dimensions change between input and output.
                                              This is typically a 1x1 convolution.
        """
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
                        nn.BatchNorm2d(out_channels),
                        Smish())
        self.conv2 = nn.Sequential(
                        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(out_channels))
        self.downsample = downsample
        self.activation = Smish()
        
    def forward(self, x):
        """Forward pass through the ResidualBlock."""
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        
        # If the dimensions have changed, apply downsampling to the residual.
        if self.downsample:
            residual = self.downsample(x)
            
        # Add the residual (skip connection).
        out += residual
        
        # Apply final activation.
        out = self.activation(out)
        return out

class LocalStage(nn.Module):
    """
    The main Local Stage model. This is a ResNet-style CNN designed to extract
    features from an image patch and regress to the 10 edge parameters.
    """
    def __init__(self, block=ResidualBlock, layers=[1,1,1,1], output_dim=10):
        """
        Initializes the LocalStage model.

        Args:
            block (nn.Module): The block type to use (ResidualBlock).
            layers (list of int): A list specifying the number of blocks in each of the four layers.
            output_dim (int): The number of output parameters to predict (10 in this case).
        """
        super().__init__()
        self.inplanes = 64 # Tracks the number of input channels for the next layer.
        
        # Initial convolutional layer to process the input image.
        self.conv1 = nn.Sequential(
                        nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3),
                        nn.BatchNorm2d(64),
                        Smish())
        
        # The main body of the network, composed of four layers of residual blocks.
        self.layer0 = self._make_layer(block, 96, layers[0], stride=1)
        self.layer1 = self._make_layer(block, 256, layers[1], stride=1)
        self.layer2 = self._make_layer(block, 384, layers[2], stride=1)
        self.layer3 = self._make_layer(block, 256, layers[3], stride=1)
        
        # Pooling layers to reduce spatial dimensions.
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers (head) to regress to the final parameters.
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=3*3*256, out_features=1024),
            nn.BatchNorm1d(1024),
            Smish(),
            nn.Linear(in_features=1024, out_features=output_dim)
        )
        
    def _make_layer(self, block, planes, blocks, kernel_size=3, stride=1, padding=1):
        """
        A helper function to create a layer consisting of multiple residual blocks.

        Args:
            block (nn.Module): The block type (ResidualBlock).
            planes (int): The number of output channels for the blocks in this layer.
            blocks (int): The number of blocks to stack in this layer.
            stride (int): The stride for the first block in the layer.

        Returns:
            nn.Sequential: A sequential container of the residual blocks.
        """
        downsample = None
        # A downsample layer is needed if the stride is not 1 or if the number of channels changes.
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes))
        
        layers = []
        # The first block might have a stride and downsampling.
        layers.append(block(self.inplanes, planes, kernel_size, stride, padding, downsample))
        self.inplanes = planes # Update inplanes for the next layer.
        
        # Subsequent blocks in the same layer have stride 1 and no downsampling.
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
            
        return nn.Sequential(*layers)
        
    def forward(self, x):
        """Forward pass for the LocalStage model."""
        # Initial convolution and pooling
        x = self.conv1(x)
        x = self.maxpool1(x)
        
        # Pass through the residual layers
        x = self.layer0(x)
        x = self.maxpool1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Final pooling and fully connected head
        x = self.maxpool2(x)
        x = self.fc(x)
        
        return x