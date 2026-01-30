"""
AirLLM-AMD Quantization Module

Provides 4-bit quantization that works without CUDA.
Uses pure NumPy for maximum compatibility.
"""

import torch
import numpy as np
from typing import Tuple, Optional

# Optional numba for JIT acceleration
try:
    from numba import jit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


class Int4Quantizer:
    """
    4-bit integer quantization for model weights.
    
    This quantizer packs two 4-bit values into each byte,
    reducing model size by ~8x compared to FP32.
    
    The quantization uses block-wise scaling to preserve accuracy:
    - Weights are divided into blocks of 64 elements
    - Each block has its own scale factor
    - Values are quantized to [-8, 7] range (4-bit signed)
    
    Example:
        # Quantize a tensor
        packed, scales, shape = Int4Quantizer.quantize_tensor(weight_tensor)
        
        # Dequantize back to float
        restored = Int4Quantizer.dequantize_tensor(packed, scales, shape)
    """
    
    @staticmethod
    def quantize_tensor(
        tensor: torch.Tensor,
        block_size: int = 64
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """
        Quantize a float tensor to 4-bit integers.
        
        Args:
            tensor: Input tensor to quantize (any shape)
            block_size: Number of elements per quantization block
            
        Returns:
            Tuple of:
            - packed: Packed 4-bit values (2 values per byte)
            - scales: Scale factors for each block
            - original_shape: Original tensor shape for restoration
        """
        original_shape = tensor.shape
        tensor = tensor.flatten().float()
        
        # Pad to multiple of block_size * 2 (for packing)
        pad_len = (block_size * 2 - len(tensor) % (block_size * 2)) % (block_size * 2)
        if pad_len > 0:
            tensor = torch.cat([
                tensor,
                torch.zeros(pad_len, dtype=tensor.dtype, device=tensor.device)
            ])
        
        tensor = tensor.reshape(-1, block_size)
        
        # Compute per-block scales
        scales = tensor.abs().max(dim=1, keepdim=True)[0]
        scales = torch.clamp(scales, min=1e-8)
        
        # Quantize to [-8, 7] range (4-bit signed)
        normalized = tensor / scales * 7.0
        quantized = torch.clamp(torch.round(normalized), -8, 7).to(torch.int8)
        
        # Pack two 4-bit values per byte
        # Layout: [high_nibble, low_nibble] -> single byte
        quantized = quantized.reshape(-1, 2)
        packed = (
            ((quantized[:, 0] + 8).to(torch.uint8) << 4) |
            ((quantized[:, 1] + 8).to(torch.uint8) & 0x0F)
        )
        
        return packed, scales.flatten().float(), original_shape
    
    @staticmethod
    def dequantize_tensor(
        packed: torch.Tensor,
        scales: torch.Tensor,
        original_shape: torch.Size,
        block_size: int = 64,
        device: str = 'cpu'
    ) -> torch.Tensor:
        """
        Dequantize 4-bit packed tensor back to float32.
        
        Args:
            packed: Packed 4-bit values from quantize_tensor
            scales: Scale factors from quantize_tensor
            original_shape: Original tensor shape
            block_size: Block size used during quantization
            device: Target device for output tensor
            
        Returns:
            Restored float32 tensor with original shape
        """
        # Use pure NumPy for reliability and AMD compatibility
        packed_np = packed.numpy().astype(np.uint8)
        scales_np = scales.float().numpy().astype(np.float32)
        
        # Unpack 4-bit values
        high = ((packed_np >> 4) & 0x0F).astype(np.int8) - 8
        low = (packed_np & 0x0F).astype(np.int8) - 8
        
        # Interleave: [h0, l0, h1, l1, ...]
        unpacked = np.empty(len(packed_np) * 2, dtype=np.float32)
        unpacked[0::2] = high.astype(np.float32)
        unpacked[1::2] = low.astype(np.float32)
        
        # Reshape to blocks and apply scales
        num_blocks = len(scales_np)
        total_elements = num_blocks * block_size
        
        # Handle padding
        if len(unpacked) < total_elements:
            unpacked = np.pad(unpacked, (0, total_elements - len(unpacked)))
        
        unpacked = unpacked[:total_elements].reshape(num_blocks, block_size)
        scales_np = scales_np.reshape(-1, 1)
        
        # Dequantize: value = quantized / 7.0 * scale
        result = (unpacked / 7.0) * scales_np
        
        # Flatten and trim to original size
        result = result.flatten()
        output_size = int(np.prod(original_shape))
        result = result[:output_size]
        
        # Convert back to torch
        tensor = torch.from_numpy(result.copy()).reshape(original_shape)
        
        if device != 'cpu':
            tensor = tensor.to(device)
        
        return tensor
    
    @staticmethod
    def get_compression_ratio(original_dtype: torch.dtype = torch.float32) -> float:
        """
        Calculate the compression ratio for 4-bit quantization.
        
        Args:
            original_dtype: Original data type (default: float32)
            
        Returns:
            Compression ratio (e.g., 8.0 for float32 -> 4-bit)
        """
        original_bits = {
            torch.float32: 32,
            torch.float16: 16,
            torch.bfloat16: 16,
            torch.int8: 8,
        }.get(original_dtype, 32)
        
        # 4-bit + small overhead for scales
        effective_bits = 4 + 0.5  # ~0.5 bits for scale factor overhead
        
        return original_bits / effective_bits


class Int8Quantizer:
    """
    8-bit integer quantization for model weights.
    
    Higher quality than 4-bit but only 4x compression vs FP32.
    """
    
    @staticmethod
    def quantize_tensor(
        tensor: torch.Tensor,
        block_size: int = 64
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """Quantize tensor to 8-bit integers."""
        original_shape = tensor.shape
        tensor = tensor.flatten().float()
        
        # Pad to block size
        pad_len = (block_size - len(tensor) % block_size) % block_size
        if pad_len > 0:
            tensor = torch.cat([
                tensor,
                torch.zeros(pad_len, dtype=tensor.dtype, device=tensor.device)
            ])
        
        tensor = tensor.reshape(-1, block_size)
        
        # Compute per-block scales
        scales = tensor.abs().max(dim=1, keepdim=True)[0]
        scales = torch.clamp(scales, min=1e-8)
        
        # Quantize to [-127, 127] range
        normalized = tensor / scales * 127.0
        quantized = torch.clamp(torch.round(normalized), -127, 127).to(torch.int8)
        
        return quantized.flatten(), scales.flatten().float(), original_shape
    
    @staticmethod
    def dequantize_tensor(
        quantized: torch.Tensor,
        scales: torch.Tensor,
        original_shape: torch.Size,
        block_size: int = 64,
        device: str = 'cpu'
    ) -> torch.Tensor:
        """Dequantize 8-bit tensor back to float32."""
        quantized_np = quantized.numpy().astype(np.float32)
        scales_np = scales.numpy().astype(np.float32)
        
        num_blocks = len(scales_np)
        total_elements = num_blocks * block_size
        
        if len(quantized_np) < total_elements:
            quantized_np = np.pad(quantized_np, (0, total_elements - len(quantized_np)))
        
        quantized_np = quantized_np[:total_elements].reshape(num_blocks, block_size)
        scales_np = scales_np.reshape(-1, 1)
        
        result = (quantized_np / 127.0) * scales_np
        result = result.flatten()[:int(np.prod(original_shape))]
        
        tensor = torch.from_numpy(result.copy()).reshape(original_shape)
        
        if device != 'cpu':
            tensor = tensor.to(device)
        
        return tensor


def check_directml_available() -> bool:
    """
    Check if DirectML is available for AMD GPU acceleration.
    
    Returns:
        True if DirectML is available, False otherwise
    """
    try:
        import torch_directml
        device = torch_directml.device()
        return True
    except ImportError:
        return False
    except Exception:
        return False


def get_directml_device():
    """
    Get the DirectML device for AMD GPU computation.
    
    Returns:
        DirectML device if available, 'cpu' otherwise
    """
    try:
        import torch_directml
        return torch_directml.device()
    except ImportError:
        return 'cpu'


def check_onnx_directml_available() -> bool:
    """
    Check if ONNX Runtime with DirectML is available.
    
    Returns:
        True if ONNX Runtime DirectML provider is available
    """
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        return 'DmlExecutionProvider' in providers
    except ImportError:
        return False


def get_system_info() -> dict:
    """
    Get system information for debugging.
    
    Returns:
        Dictionary with system and GPU information
    """
    import platform
    
    info = {
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "directml_available": check_directml_available(),
        "onnx_directml_available": check_onnx_directml_available(),
        "numba_available": HAS_NUMBA,
    }
    
    try:
        import onnxruntime as ort
        info["onnxruntime_version"] = ort.__version__
        info["onnx_providers"] = ort.get_available_providers()
    except ImportError:
        info["onnxruntime_version"] = None
        info["onnx_providers"] = []
    
    return info


def test_quantization() -> bool:
    """
    Test quantization accuracy.
    
    Returns:
        True if all tests pass
    """
    print("\n" + "="*60)
    print("Testing AirLLM-AMD Quantization")
    print("="*60)
    
    test_cases = [
        (64, 64),      # Small
        (512, 512),    # Medium
        (4096, 4096),  # Large (like weight matrices)
    ]
    
    all_passed = True
    
    print("\n4-bit Quantization:")
    for shape in test_cases:
        original = torch.randn(*shape)
        
        packed, scales, orig_shape = Int4Quantizer.quantize_tensor(original)
        restored = Int4Quantizer.dequantize_tensor(packed, scales, orig_shape)
        
        error = (original - restored).abs().mean().item()
        max_error = (original - restored).abs().max().item()
        
        status = "PASS" if error < 0.1 else "FAIL"
        if error >= 0.1:
            all_passed = False
        
        compression = (np.prod(shape) * 4) / len(packed)
        print(f"  {shape}: mean_err={error:.4f}, max_err={max_error:.4f}, "
              f"compression={compression:.1f}x [{status}]")
    
    print("\n8-bit Quantization:")
    for shape in test_cases:
        original = torch.randn(*shape)
        
        quantized, scales, orig_shape = Int8Quantizer.quantize_tensor(original)
        restored = Int8Quantizer.dequantize_tensor(quantized, scales, orig_shape)
        
        error = (original - restored).abs().mean().item()
        max_error = (original - restored).abs().max().item()
        
        status = "PASS" if error < 0.05 else "FAIL"
        if error >= 0.05:
            all_passed = False
        
        print(f"  {shape}: mean_err={error:.4f}, max_err={max_error:.4f} [{status}]")
    
    print("\n" + "="*60)
    print(f"Overall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print("="*60)
    
    return all_passed


if __name__ == "__main__":
    print("\nSystem Info:")
    for key, value in get_system_info().items():
        print(f"  {key}: {value}")
    
    test_quantization()
