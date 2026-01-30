"""
AirLLM-AMD: Run Large Language Models on AMD GPUs

A drop-in replacement for AirLLM that works with AMD GPUs using:
- ONNX Runtime with DirectML for inference
- Custom 4-bit quantization without CUDA dependency
- Memory-efficient model loading

Supports running 33B+ parameter models on consumer AMD GPUs (16GB VRAM).

Example:
    from airllm_amd import AutoModel
    
    model = AutoModel.from_pretrained(
        "deepseek-ai/deepseek-coder-33b-instruct",
        compression="4bit"
    )
    
    output = model.generate("Write a Python function to sort a list")
    print(output)
"""

__version__ = "0.1.0"
__author__ = "LocalLLM_IDE Contributors"

from .model import AutoModel, AMDModelServer
from .quantization import Int4Quantizer, check_directml_available, get_directml_device

__all__ = [
    "AutoModel",
    "AMDModelServer", 
    "Int4Quantizer",
    "check_directml_available",
    "get_directml_device",
]
