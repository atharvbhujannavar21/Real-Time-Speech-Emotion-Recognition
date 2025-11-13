"""
CNN + BiLSTM/GRU model for Speech Emotion Recognition
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal, Union, Tuple
from dataclasses import dataclass

from .attention import AttentionLayer, MultiHeadAttention


@dataclass
class SERModelConfig:
    """Configuration for SER model"""
    num_classes: int = 8
    input_dim: int = 128  # Mel spectrogram frequency bins
    cnn_channels: list = None
    cnn_kernel_sizes: list = None
    cnn_pool_sizes: list = None
    rnn_type: Literal['LSTM', 'GRU'] = 'BiLSTM'
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 2
    rnn_dropout: float = 0.3
    use_attention: bool = True
    attention_type: Literal['simple', 'multihead'] = 'multihead'
    num_attention_heads: int = 8
    fc_hidden_dims: list = None
    dropout: float = 0.5
    
    def __post_init__(self):
        if self.cnn_channels is None:
            self.cnn_channels = [32, 64, 128, 256]
        if self.cnn_kernel_sizes is None:
            self.cnn_kernel_sizes = [3, 3, 3, 3]
        if self.cnn_pool_sizes is None:
            self.cnn_pool_sizes = [2, 2, 2, 2]
        if self.fc_hidden_dims is None:
            self.fc_hidden_dims = [512, 256]


class SERModel(nn.Module):
    """
    CNN + BiLSTM/GRU model for Speech Emotion Recognition
    """
    
    def __init__(self, config: SERModelConfig):
        super().__init__()
        self.config = config
        self.rnn_type = config.rnn_type
        
        # CNN feature extraction layers
        self.cnn_layers = nn.ModuleList()
        in_channels = 1  # Input is single-channel mel spectrogram
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(
            zip(config.cnn_channels, config.cnn_kernel_sizes, config.cnn_pool_sizes)
        ):
            self.cnn_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels,
                        kernel_size=(kernel_size, kernel_size),
                        padding=(kernel_size // 2, kernel_size // 2)
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d((pool_size, pool_size)),
                    nn.Dropout2d(0.2)
                )
            )
            in_channels = out_channels
        
        # Calculate CNN output dimension
        # This will be computed dynamically based on input size
        self.cnn_output_dim = config.cnn_channels[-1]
        
        # RNN layers for temporal modeling
        rnn_input_dim = self.cnn_output_dim
        
        if config.rnn_type == 'BiLSTM':
            self.rnn = nn.LSTM(
                input_size=rnn_input_dim,
                hidden_size=config.rnn_hidden_dim,
                num_layers=config.rnn_num_layers,
                dropout=config.rnn_dropout if config.rnn_num_layers > 1 else 0,
                bidirectional=True,
                batch_first=True
            )
            rnn_output_dim = config.rnn_hidden_dim * 2  # Bidirectional
        elif config.rnn_type == 'BiGRU':
            self.rnn = nn.GRU(
                input_size=rnn_input_dim,
                hidden_size=config.rnn_hidden_dim,
                num_layers=config.rnn_num_layers,
                dropout=config.rnn_dropout if config.rnn_num_layers > 1 else 0,
                bidirectional=True,
                batch_first=True
            )
            rnn_output_dim = config.rnn_hidden_dim * 2
        elif config.rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=rnn_input_dim,
                hidden_size=config.rnn_hidden_dim,
                num_layers=config.rnn_num_layers,
                dropout=config.rnn_dropout if config.rnn_num_layers > 1 else 0,
                bidirectional=False,
                batch_first=True
            )
            rnn_output_dim = config.rnn_hidden_dim
        elif config.rnn_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=rnn_input_dim,
                hidden_size=config.rnn_hidden_dim,
                num_layers=config.rnn_num_layers,
                dropout=config.rnn_dropout if config.rnn_num_layers > 1 else 0,
                bidirectional=False,
                batch_first=True
            )
            rnn_output_dim = config.rnn_hidden_dim
        else:
            raise ValueError(f"Unknown RNN type: {config.rnn_type}")
        
        # Attention mechanism
        self.use_attention = config.use_attention
        if config.use_attention:
            if config.attention_type == 'multihead':
                self.attention = MultiHeadAttention(
                    hidden_dim=rnn_output_dim,
                    num_heads=config.num_attention_heads,
                    dropout=config.dropout
                )
            else:
                self.attention = AttentionLayer(rnn_output_dim)
            attention_output_dim = rnn_output_dim
        else:
            attention_output_dim = rnn_output_dim
        
        # Fully connected layers
        self.fc_layers = nn.ModuleList()
        in_dim = attention_output_dim
        
        for hidden_dim in config.fc_hidden_dims:
            self.fc_layers.append(
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(config.dropout)
                )
            )
            in_dim = hidden_dim
        
        # Final classification layer
        self.classifier = nn.Linear(in_dim, config.num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass
        Args:
            x: (batch, freq, time) or (batch, 1, freq, time) mel spectrogram
            return_attention: Whether to return attention weights
        Returns:
            logits: (batch, num_classes)
            attention_weights: (batch, seq_len) if return_attention=True
        """
        # Add channel dimension if needed
        if len(x.shape) == 3:
            x = x.unsqueeze(1)  # (batch, 1, freq, time)
        
        batch_size = x.shape[0]
        
        # CNN feature extraction
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
        
        # Reshape for RNN: (batch, channels, freq, time) -> (batch, time, channels)
        # Use global average pooling over frequency dimension
        if len(x.shape) == 4:
            batch, channels, freq, time = x.shape
            # Global average pooling over frequency: (batch, channels, freq, time) -> (batch, channels, time)
            x = x.mean(dim=2)  # Average over frequency dimension
            # Permute to (batch, time, channels) for RNN
            x = x.permute(0, 2, 1)  # (batch, time, channels)
        else:
            # Already in correct format
            batch, time, features = x.shape
            x = x
        
        # RNN temporal modeling
        rnn_out, _ = self.rnn(x)  # (batch, time, hidden_dim)
        
        # Attention mechanism
        attention_weights = None
        if self.use_attention:
            if isinstance(self.attention, MultiHeadAttention):
                rnn_out, attention_weights = self.attention(rnn_out)
                # Global average pooling over time dimension
                context = rnn_out.mean(dim=1)  # (batch, hidden_dim)
            else:
                context, attention_weights = self.attention(rnn_out)
        else:
            # Use last hidden state or mean pooling
            context = rnn_out.mean(dim=1)  # (batch, hidden_dim)
        
        # Fully connected layers
        for fc_layer in self.fc_layers:
            context = fc_layer(context)
        
        # Classification
        logits = self.classifier(context)
        
        if return_attention:
            return logits, attention_weights
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classification"""
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        
        batch_size = x.shape[0]
        
        # CNN
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
        
        # Reshape for RNN: Use global average pooling over frequency
        if len(x.shape) == 4:
            batch, channels, freq, time = x.shape
            # Global average pooling over frequency
            x = x.mean(dim=2)  # (batch, channels, time)
            # Permute to (batch, time, channels) for RNN
            x = x.permute(0, 2, 1)  # (batch, time, channels)
        
        # RNN
        rnn_out, _ = self.rnn(x)
        
        # Attention
        if self.use_attention:
            if isinstance(self.attention, MultiHeadAttention):
                rnn_out, _ = self.attention(rnn_out)
                context = rnn_out.mean(dim=1)
            else:
                context, _ = self.attention(rnn_out)
        else:
            context = rnn_out.mean(dim=1)
        
        # FC layers
        for fc_layer in self.fc_layers:
            context = fc_layer(context)
        
        return context

