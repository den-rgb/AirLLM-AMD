"""
AirLLM-AMD: Run Large Language Models on AMD GPUs
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

setup(
    name="airllm-amd",
    version="0.1.0",
    author="LocalLLM_IDE Contributors",
    description="Run Large Language Models on AMD GPUs using ONNX Runtime with DirectML",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/YOUR_USERNAME/airllm-amd",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.20.0",
        "accelerate>=0.20.0",
    ],
    extras_require={
        "directml": [
            "onnxruntime-directml>=1.15.0",
            "optimum[onnxruntime]>=1.12.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: Microsoft :: Windows",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="llm amd gpu directml onnx inference deepseek qwen",
    project_urls={
        "Bug Reports": "https://github.com/YOUR_USERNAME/airllm-amd/issues",
        "Source": "https://github.com/YOUR_USERNAME/airllm-amd",
    },
)
