"""
Attention visualization for SER model
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


def visualize_attention_heatmap(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    attention_weights: torch.Tensor,
    save_path: Optional[str] = None,
    title: str = "Attention Heatmap"
):
    """
    Visualize attention weights over time
    Args:
        model: Trained model
        input_tensor: Input spectrogram (1, freq, time) or (1, 1, freq, time)
        attention_weights: Attention weights from model (seq_len,) or (batch, seq_len)
        save_path: Path to save visualization
        title: Plot title
    """
    # Prepare input
    if len(input_tensor.shape) == 3:
        input_tensor = input_tensor.unsqueeze(0)
    
    # Get spectrogram for visualization
    if len(input_tensor.shape) == 4:
        spec = input_tensor[0, 0].cpu().numpy()
    else:
        spec = input_tensor[0].cpu().numpy()
    
    # Prepare attention weights
    if len(attention_weights.shape) > 1:
        attention_weights = attention_weights[0]  # Take first batch
    
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.cpu().numpy()
    
    # Create visualization
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Spectrogram
    im1 = axes[0].imshow(spec, aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title('Mel Spectrogram')
    axes[0].set_xlabel('Time Frame')
    axes[0].set_ylabel('Frequency Bin')
    plt.colorbar(im1, ax=axes[0])
    
    # Attention weights
    # Reshape attention to match time dimension if needed
    if len(attention_weights) != spec.shape[1]:
        # Interpolate attention weights to match time dimension
        from scipy.interpolate import interp1d
        x_old = np.linspace(0, 1, len(attention_weights))
        x_new = np.linspace(0, 1, spec.shape[1])
        f = interp1d(x_old, attention_weights, kind='linear')
        attention_weights = f(x_new)
    
    # Create attention heatmap over spectrogram
    attention_2d = np.tile(attention_weights, (spec.shape[0], 1))
    
    im2 = axes[1].imshow(attention_2d, aspect='auto', origin='lower', cmap='hot')
    axes[1].set_title('Attention Weights Over Time')
    axes[1].set_xlabel('Time Frame')
    axes[1].set_ylabel('Frequency Bin')
    plt.colorbar(im2, ax=axes[1])
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def get_attention_weights(
    model: torch.nn.Module,
    input_tensor: torch.Tensor
) -> torch.Tensor:
    """
    Get attention weights from model
    Args:
        model: Trained model with attention
        input_tensor: Input spectrogram
    Returns:
        Attention weights
    """
    model.eval()
    
    with torch.no_grad():
        _, attention_weights = model(input_tensor, return_attention=True)
    
    return attention_weights

