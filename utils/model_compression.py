"""
Model compression and quantization utilities
"""
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional

# Optional imports for ONNX (may not be available on Windows due to path length issues)
try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX not available. Model compression features will be limited.")
    print("Install ONNX only if needed: pip install onnx onnxruntime")
    print("Note: On Windows, you may need to enable long path support.")


def quantize_model_pytorch(
    model: nn.Module,
    calibration_data: torch.utils.data.DataLoader,
    device: torch.device
) -> nn.Module:
    """
    Quantize PyTorch model using dynamic quantization
    Args:
        model: Trained model
        calibration_data: DataLoader for calibration
        device: Device to use
    Returns:
        Quantized model
    """
    model.eval()
    model = model.to('cpu')  # Quantization works on CPU
    
    # Dynamic quantization
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear, nn.LSTM, nn.GRU},
        dtype=torch.qint8
    )
    
    return quantized_model


def export_to_onnx(
    model: nn.Module,
    save_path: str,
    input_shape: tuple = (1, 128, 500),
    opset_version: int = 13
):
    """
    Export PyTorch model to ONNX format
    Args:
        model: Trained model
        save_path: Path to save ONNX model
        input_shape: Input shape (batch, freq, time)
        opset_version: ONNX opset version
    """
    if not ONNX_AVAILABLE:
        raise ImportError(
            "ONNX is not available. Please install it first:\n"
            "  pip install onnx onnxruntime\n"
            "Note: On Windows, you may need to enable long path support."
        )
    
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, *input_shape)
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        input_names=['spectrogram'],
        output_names=['emotion_logits'],
        dynamic_axes={
            'spectrogram': {0: 'batch_size', 2: 'time'},
            'emotion_logits': {0: 'batch_size'}
        },
        opset_version=opset_version,
        do_constant_folding=True
    )
    
    # Verify ONNX model
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    
    print(f"Model exported to {save_path}")
    print(f"Model size: {Path(save_path).stat().st_size / 1024 / 1024:.2f} MB")


def optimize_onnx_model(onnx_path: str, optimized_path: str):
    """
    Optimize ONNX model using ONNX Runtime optimizations
    Args:
        onnx_path: Path to original ONNX model
        optimized_path: Path to save optimized model
    """
    if not ONNX_AVAILABLE:
        raise ImportError("ONNX is not available. Please install it first.")
    
    try:
        from onnxruntime.transformers import optimizer
        
        # Optimize model
        optimized_model = optimizer.optimize_model(
            onnx_path,
            model_type='bert',  # Use bert as base, adjust if needed
            num_heads=0,
            hidden_size=0
        )
        
        optimized_model.save_model_to_file(optimized_path)
        print(f"Optimized model saved to {optimized_path}")
    except ImportError:
        print("Warning: ONNX Runtime transformers optimizer not available.")
        print("Skipping optimization step.")


def quantize_onnx_model(
    onnx_path: str,
    quantized_path: str,
    calibration_data: torch.utils.data.DataLoader
):
    """
    Quantize ONNX model using ONNX Runtime quantization
    Args:
        onnx_path: Path to ONNX model
        quantized_path: Path to save quantized model
        calibration_data: DataLoader for calibration
    """
    if not ONNX_AVAILABLE:
        raise ImportError("ONNX is not available. Please install it first.")
    
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        quantize_dynamic(
            model_input=onnx_path,
            model_output=quantized_path,
            weight_type=QuantType.QUInt8
        )
        
        print(f"Quantized model saved to {quantized_path}")
    except ImportError:
        raise ImportError("ONNX Runtime quantization not available.")


def compare_model_sizes(model_path: str, onnx_path: str, quantized_path: str = None):
    """Compare sizes of different model formats"""
    sizes = {}
    
    # PyTorch model
    if Path(model_path).exists():
        sizes['PyTorch'] = Path(model_path).stat().st_size / 1024 / 1024
    
    # ONNX model
    if Path(onnx_path).exists():
        sizes['ONNX'] = Path(onnx_path).stat().st_size / 1024 / 1024
    
    # Quantized ONNX
    if quantized_path and Path(quantized_path).exists():
        sizes['ONNX Quantized'] = Path(quantized_path).stat().st_size / 1024 / 1024
    
    print("\nModel Size Comparison:")
    print("-" * 40)
    for format_name, size_mb in sizes.items():
        print(f"{format_name:20s}: {size_mb:6.2f} MB")
    print("-" * 40)
    
    return sizes


def compress_model(
    model_path: str,
    output_dir: str = 'models/compressed',
    input_shape: tuple = (1, 128, 500),
    calibration_data: Optional[torch.utils.data.DataLoader] = None
):
    """
    Complete model compression pipeline
    Args:
        model_path: Path to PyTorch model
        output_dir: Output directory for compressed models
        input_shape: Input shape for ONNX export
        calibration_data: Optional calibration data for quantization
    """
    if not ONNX_AVAILABLE:
        print("Error: ONNX is required for model compression.")
        print("Please install ONNX first:")
        print("  pip install onnx onnxruntime")
        print("\nNote: On Windows, you may encounter path length errors.")
        print("See INSTALL_WINDOWS.md for solutions.")
        return
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    checkpoint = torch.load(model_path, map_location='cpu')
    from src.models import SERModel, SERModelConfig
    config = checkpoint.get('config', SERModelConfig())
    model = SERModel(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Export to ONNX
    onnx_path = os.path.join(output_dir, 'model.onnx')
    export_to_onnx(model, onnx_path, input_shape)
    
    # Optimize ONNX
    optimized_path = os.path.join(output_dir, 'model_optimized.onnx')
    try:
        optimize_onnx_model(onnx_path, optimized_path)
    except Exception as e:
        print(f"ONNX optimization failed: {e}")
        optimized_path = onnx_path
    
    # Quantize ONNX if calibration data provided
    if calibration_data is not None:
        quantized_path = os.path.join(output_dir, 'model_quantized.onnx')
        try:
            quantize_onnx_model(optimized_path, quantized_path, calibration_data)
            compare_model_sizes(model_path, onnx_path, quantized_path)
        except Exception as e:
            print(f"ONNX quantization failed: {e}")
            compare_model_sizes(model_path, onnx_path)
    else:
        compare_model_sizes(model_path, onnx_path)
    
    print(f"\nCompressed models saved to {output_dir}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Model Compression')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to PyTorch model')
    parser.add_argument('--output_dir', type=str, default='models/compressed',
                        help='Output directory')
    parser.add_argument('--input_shape', type=int, nargs=3, default=[1, 128, 500],
                        help='Input shape (batch, freq, time)')
    
    args = parser.parse_args()
    
    compress_model(
        model_path=args.model_path,
        output_dir=args.output_dir,
        input_shape=tuple(args.input_shape)
    )

