"""
Grad-CAM visualization for SER model
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Optional, Tuple


class GradCAM:
    """Grad-CAM implementation for CNN layers"""
    
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Save activation maps"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Save gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate Class Activation Map"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (channels, H, W)
        activations = self.activations[0]  # (channels, H, W)
        
        # Compute weights (global average pooling of gradients)
        weights = torch.mean(gradients, dim=(1, 2))  # (channels,)
        
        # Generate CAM
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


def generate_gradcam_visualization(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    class_idx: Optional[int] = None,
    save_path: Optional[str] = None,
    title: str = "Grad-CAM Visualization"
) -> np.ndarray:
    """
    Generate and visualize Grad-CAM
    Args:
        model: Trained model
        input_tensor: Input spectrogram (1, freq, time) or (1, 1, freq, time)
        target_layer: Target CNN layer to visualize
        class_idx: Class index to visualize (None for predicted class)
        save_path: Path to save visualization
        title: Plot title
    Returns:
        CAM heatmap
    """
    # Prepare input
    if len(input_tensor.shape) == 3:
        input_tensor = input_tensor.unsqueeze(0)
    
    # Generate CAM
    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate_cam(input_tensor, class_idx)
    
    # Get input spectrogram for visualization
    if len(input_tensor.shape) == 4:
        spec = input_tensor[0, 0].cpu().numpy()
    else:
        spec = input_tensor[0].cpu().numpy()
    
    # Resize CAM to match input size
    cam_resized = cv2.resize(cam, (spec.shape[1], spec.shape[0]))
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original spectrogram
    axes[0].imshow(spec, aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title('Original Spectrogram')
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Frequency')
    
    # CAM heatmap
    im = axes[1].imshow(cam_resized, aspect='auto', origin='lower', cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Frequency')
    plt.colorbar(im, ax=axes[1])
    
    # Overlay
    axes[2].imshow(spec, aspect='auto', origin='lower', cmap='gray', alpha=0.7)
    axes[2].imshow(cam_resized, aspect='auto', origin='lower', cmap='jet', alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].set_xlabel('Time')
    axes[2].set_ylabel('Frequency')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grad-CAM visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    return cam_resized

