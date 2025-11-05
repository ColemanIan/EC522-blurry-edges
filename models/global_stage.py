"""
This script defines the global stage of the Blurry-Edges model.
The global stage is a Transformer-based network that refines the initial parameter
estimates from the local stage by considering the global context of all patches in an image.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """
    Generates 2D positional encodings for the input sequence of patches.
    Since the patches are arranged in a 2D grid, this encoding provides the model
    with information about the absolute position of each patch within the image.
    This is crucial for the Transformer, which is otherwise permutation-invariant.

    The encoding is created by concatenating two separate 1D sinusoidal encodings,
    one for the row (Y) position and one for the column (X) position.
    """
    def __init__(self, d_model, max_len, stride, device = None):
        """
        Initializes the PositionalEncoding module.

        Args:
            d_model (int): The dimensionality of the model's embeddings. Must be even.
            max_len (int): The maximum number of patches along one dimension (e.g., height or width).
            stride (int): The stride at which patches are extracted.
            device (torch.device, optional): The device to create the encoding on.
        """
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, but got {d_model}")
        
        d_model_half = int(d_model / 2)
        
        # Create a grid of positions.
        position = torch.linspace(0, (max_len-1)*stride, max_len)
        pe = torch.zeros((max_len, max_len, d_model))
        
        # The 'div_term' is used to create different frequencies for the sinusoids.
        div_term = torch.exp(torch.arange(0, d_model_half, 2) * (-2 * math.log(10000.0) / d_model)).unsqueeze(0).unsqueeze(0)
        
        # --- Encoding for Y position (rows) ---
        # Apply sin to even indices in the first half of the embedding.
        pe[:, :, 0:d_model_half:2] = torch.sin(position.unsqueeze(1).unsqueeze(1) * div_term)
        # Apply cos to odd indices in the first half of the embedding.
        pe[:, :, 1:d_model_half:2] = torch.cos(position.unsqueeze(1).unsqueeze(1) * div_term)
        
        # --- Encoding for X position (columns) ---
        # Apply sin to even indices in the second half of the embedding.
        pe[:, :, d_model_half:d_model:2] = torch.sin(position.unsqueeze(0).unsqueeze(2) * div_term)
        # Apply cos to odd indices in the second half of the embedding.
        pe[:, :, d_model_half+1:d_model:2] = torch.cos(position.unsqueeze(0).unsqueeze(2) * div_term)
        
        # Flatten the 2D grid of encodings into a 1D sequence and add a batch dimension.
        self.pe = pe.flatten(start_dim=0, end_dim=1).unsqueeze(0).to(device)
        
    def forward(self, x):
        """
        Adds the positional encoding to the input tensor.

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, sequence_length, d_model).

        Returns:
            torch.Tensor: The input tensor with added positional encoding.
        """
        # Add the positional encoding to the input embeddings.
        x += self.pe[:, :x.size(1), :]
        return x

class GlobalStage(nn.Module):
    """
    The main Global Stage model, which is a Transformer Encoder.
    It takes the sequence of patch parameters from the local stage, adds positional
    information, and processes them through several self-attention layers to produce
    refined, globally consistent parameters.
    """
    def __init__(self, max_len=64, stride=2, in_parameter_size=38, out_parameter_size=12, d_model=128, nhead=8, num_encoder_layers=8, \
                    dim_feedforward=256, layer_norm_eps=1e-5, batch_first=True, bias=True, device=None):
        """
        Initializes the GlobalStage model.

        Args:
            max_len (int): Max patches along one dimension.
            stride (int): Patch extraction stride.
            in_parameter_size (int): The size of the input feature vector for each patch.
            out_parameter_size (int): The size of the output (refined) parameter vector for each patch.
            d_model (int): The dimensionality of the embeddings within the transformer.
            nhead (int): The number of attention heads in the multi-head attention models.
            num_encoder_layers (int): The number of sub-encoder-layers in the encoder.
            dim_feedforward (int): The dimension of the feedforward network model.
            layer_norm_eps (float): The eps value in layer normalization components.
            batch_first (bool): If True, then the input and output tensors are provided as (batch, seq, feature).
            bias (bool): If True, bias is used in the layers.
            device (torch.device, optional): The device to run the model on.
        """
        super().__init__()
        # A linear layer to projection the input parameters into the model's embedding space (d_model).
        self.in_src_projection = nn.Linear(in_features=in_parameter_size, out_features=d_model)
        
        # The 2D positional encoding module.
        self.positional_encoding = PositionalEncoding(d_model=d_model, max_len=max_len, stride=stride, device=device)
        
        # The standard PyTorch Transformer Encoder Layer.
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=0.1,
                                                    activation=F.relu, layer_norm_eps=layer_norm_eps, batch_first=batch_first, norm_first=False,
                                                    bias=bias, device=device)
        encoder_norm = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, device=device)
        
        # The full Transformer Encoder, which stacks multiple encoder layers.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)
        
        # A final linear layer to project the transformer's output back to the desired output parameter size.
        self.generator = nn.Linear(in_features=d_model, out_features=out_parameter_size)
        
    def forward(self, src):
        """
        Forward pass for the GlobalStage model.

        Args:
            src (torch.Tensor): The input sequence of patch parameters from the local stage.
                                Shape: (batch_size, sequence_length, in_parameter_size).

        Returns:
            torch.Tensor: The refined sequence of patch parameters.
                          Shape: (batch_size, sequence_length, out_parameter_size).
        """
        # 1. Project input features to the model's embedding dimension.
        # 2. Add positional encoding.
        src_emb = self.positional_encoding(self.in_src_projection(src))
        
        # 3. Pass through the transformer encoder.
        outs = self.encoder(src_emb)
        
        # 4. Project the output to the final parameter size.
        outs = self.generator(outs)
        return outs