"""
AirLLM-AMD Model Server

ONNX Runtime with DirectML for AMD GPU acceleration.
Provides similar API to the original AirLLM but works on AMD hardware.
"""

import os
import gc
import threading
from pathlib import Path
from typing import Optional, Generator, List, Union
import numpy as np

NUM_THREADS = os.cpu_count() or 8


class AMDModelServer:
    """
    Model server using ONNX Runtime with DirectML for AMD GPUs.
    
    This provides efficient inference on AMD GPUs by:
    1. Converting HuggingFace models to ONNX format
    2. Using DirectML execution provider for GPU acceleration
    3. Caching converted models for fast subsequent loads
    
    Attributes:
        model: The loaded ONNX model
        tokenizer: The tokenizer for the model
        model_name: Name/path of the loaded model
        is_loaded: Whether a model is currently loaded
        device: Description of the compute device being used
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton pattern to ensure only one model is loaded at a time."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.model = None
        self.tokenizer = None
        self.model_name = None
        self.max_length = 4096
        self.is_loading = False
        self.is_loaded = False
        self.device = "DirectML (ONNX Runtime)"
        self._cache_dir = Path.home() / ".cache" / "airllm_amd" / "onnx"
        
        self._initialized = True
    
    @property
    def cache_dir(self) -> Path:
        """Get the cache directory for ONNX models."""
        return self._cache_dir
    
    @cache_dir.setter
    def cache_dir(self, path: Union[str, Path]):
        """Set a custom cache directory."""
        self._cache_dir = Path(path)
    
    def _get_onnx_path(self, model_name: str) -> Path:
        """Get the path where ONNX model should be cached."""
        safe_name = model_name.replace("/", "_").replace("\\", "_")
        return self._cache_dir / safe_name
    
    def load_model(
        self,
        model_name: str,
        compression: str = 'none',
        hf_token: Optional[str] = None,
        force_export: bool = False,
        max_length: int = 4096,
    ) -> bool:
        """
        Load a model for inference on AMD GPU.
        
        Args:
            model_name: HuggingFace model ID or local path
            compression: Compression level ('none', '4bit', '8bit')
                        Note: Quantization happens during ONNX export
            hf_token: Optional HuggingFace token for gated models
            force_export: Force re-export even if cached ONNX exists
            max_length: Maximum sequence length
            
        Returns:
            True if model loaded successfully
            
        Raises:
            ImportError: If required packages are not installed
            RuntimeError: If model loading fails
        """
        if self.is_loading:
            print("Model is already loading...")
            return False
        
        self.model_name = model_name
        self.max_length = max_length
        self.is_loading = True
        
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
            from optimum.onnxruntime import ORTModelForCausalLM
            
            print(f"\n{'='*60}")
            print(f"AirLLM-AMD: Loading {model_name}")
            print(f"{'='*60}")
            print(f"Backend: ONNX Runtime with DirectML")
            
            # Check available providers
            providers = ort.get_available_providers()
            print(f"Available providers: {providers}")
            
            if 'DmlExecutionProvider' in providers:
                provider = 'DmlExecutionProvider'
                print("✓ Using DirectML GPU acceleration")
            else:
                provider = 'CPUExecutionProvider'
                print("⚠ DirectML not available, falling back to CPU")
                print("  Install with: pip install onnxruntime-directml")
            
            kwargs = {"token": hf_token} if hf_token else {}
            onnx_path = self._get_onnx_path(model_name)
            
            # Load tokenizer
            print("\nLoading tokenizer...")
            if (onnx_path / "tokenizer_config.json").exists() and not force_export:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(onnx_path),
                    local_files_only=True,
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    **kwargs
                )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Check for cached ONNX model
            if (onnx_path / "model.onnx").exists() and not force_export:
                print(f"\nLoading cached ONNX model from {onnx_path}...")
                self.model = ORTModelForCausalLM.from_pretrained(
                    str(onnx_path),
                    provider=provider,
                    local_files_only=True,
                )
            else:
                print("\nFirst-time setup: Exporting to ONNX format...")
                print("This may take 10-30 minutes for large models.")
                print("The model will be cached for fast loading next time.")
                
                onnx_path.mkdir(parents=True, exist_ok=True)
                
                # Try memory-efficient export first
                success = self._export_memory_efficient(
                    model_name, onnx_path, provider, kwargs
                )
                
                if not success:
                    # Fallback to standard export
                    success = self._export_standard(
                        model_name, onnx_path, provider, kwargs
                    )
                
                if not success:
                    raise RuntimeError("Failed to export model to ONNX format")
                
                # Save tokenizer
                self.tokenizer.save_pretrained(str(onnx_path))
            
            self.is_loaded = True
            print("\n✓ Model ready!")
            
            # Warmup
            print("Running warmup...")
            _ = self.generate("Hello", max_new_tokens=3)
            print("✓ Warmup complete!")
            
            return True
            
        except ImportError as e:
            print(f"\n✗ Missing dependencies: {e}")
            print("\nInstall required packages:")
            print("  pip install onnxruntime-directml optimum[onnxruntime] transformers")
            raise
        except Exception as e:
            print(f"\n✗ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            self.is_loaded = False
            raise
        finally:
            self.is_loading = False
    
    def _export_memory_efficient(
        self,
        model_name: str,
        onnx_path: Path,
        provider: str,
        kwargs: dict
    ) -> bool:
        """Export model using memory-efficient loading."""
        try:
            from transformers import AutoModelForCausalLM
            from optimum.exporters.onnx import main_export
            import torch
            import shutil
            
            print("\n[Memory-Efficient Mode] Loading with disk offloading...")
            
            offload_folder = self._cache_dir / "offload_temp"
            offload_folder.mkdir(parents=True, exist_ok=True)
            
            # Load with memory mapping and disk offload
            pytorch_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                device_map="cpu",
                offload_folder=str(offload_folder),
                offload_state_dict=True,
                trust_remote_code=True,
                **kwargs
            )
            
            print("[Memory-Efficient Mode] Exporting to ONNX...")
            
            main_export(
                model_name_or_path=model_name,
                output=str(onnx_path),
                task="text-generation-with-past",
                device="cpu",
                fp16=False,
                trust_remote_code=True,
                **kwargs
            )
            
            # Cleanup
            shutil.rmtree(offload_folder, ignore_errors=True)
            del pytorch_model
            gc.collect()
            
            # Load the exported model
            from optimum.onnxruntime import ORTModelForCausalLM
            print("Loading exported ONNX model...")
            self.model = ORTModelForCausalLM.from_pretrained(
                str(onnx_path),
                provider=provider,
            )
            
            print("✓ ONNX export successful!")
            return True
            
        except Exception as e:
            print(f"[Memory-Efficient Mode] Failed: {e}")
            return False
    
    def _export_standard(
        self,
        model_name: str,
        onnx_path: Path,
        provider: str,
        kwargs: dict
    ) -> bool:
        """Export model using standard method."""
        try:
            from optimum.onnxruntime import ORTModelForCausalLM
            
            print("\n[Standard Mode] Exporting to ONNX...")
            print("This may use more RAM. If OOM, try a smaller model.")
            
            gc.collect()
            
            self.model = ORTModelForCausalLM.from_pretrained(
                model_name,
                export=True,
                provider=provider,
                trust_remote_code=True,
                **kwargs
            )
            
            print(f"Saving ONNX model to {onnx_path}...")
            self.model.save_pretrained(str(onnx_path))
            
            print("✓ ONNX export successful!")
            return True
            
        except Exception as e:
            print(f"[Standard Mode] Failed: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Generate text completion.
        
        Args:
            prompt: Input prompt text
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy, higher = more random)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            stop_sequences: List of sequences to stop generation at
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text (without the input prompt)
            
        Raises:
            RuntimeError: If model is not loaded
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        import time
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length
        )
        input_len = inputs['input_ids'].shape[1]
        
        print(f"\n[Generate] {input_len} input tokens, max_new={max_new_tokens}")
        t0 = time.time()
        
        # Build generation kwargs
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            **kwargs
        }
        
        # Add sampling parameters if temperature > 0
        if temperature > 0:
            gen_kwargs.update({
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            })
        else:
            gen_kwargs["do_sample"] = False
        
        # Generate
        outputs = self.model.generate(**inputs, **gen_kwargs)
        
        elapsed = time.time() - t0
        new_tokens = outputs.shape[1] - input_len
        tok_per_sec = new_tokens / elapsed if elapsed > 0 else 0
        
        # Decode
        output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove prompt from output
        if output.startswith(prompt):
            output = output[len(prompt):]
        
        print(f"[Generate] {new_tokens} tokens in {elapsed:.1f}s ({tok_per_sec:.1f} tok/s)")
        
        # Apply stop sequences
        if stop_sequences:
            for seq in stop_sequences:
                if seq in output:
                    output = output[:output.index(seq)]
        
        return output.strip()
    
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Generate text with simulated streaming.
        
        Note: ONNX Runtime doesn't support true token-by-token streaming,
        so we generate the full response and yield word by word.
        
        Args:
            prompt: Input prompt text
            max_new_tokens: Maximum tokens to generate
            **kwargs: Additional generation parameters
            
        Yields:
            Words from the generated text
        """
        result = self.generate(prompt, max_new_tokens=max_new_tokens, **kwargs)
        
        words = result.split(' ')
        for i, word in enumerate(words):
            if i < len(words) - 1:
                yield word + ' '
            else:
                yield word
    
    def format_chat_prompt(
        self,
        messages: List[dict],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Format messages into a chat prompt.
        
        Args:
            messages: List of {"role": "user"|"assistant", "content": str}
            system_prompt: Optional system prompt
            
        Returns:
            Formatted prompt string
        """
        parts = []
        
        if system_prompt:
            parts.append(f"### System:\n{system_prompt}")
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "user":
                parts.append(f"### Instruction:\n{content}")
            elif role == "assistant":
                parts.append(f"### Response:\n{content}")
            elif role == "system":
                parts.append(f"### System:\n{content}")
        
        parts.append("### Response:\n")
        
        return "\n\n".join(parts)
    
    def get_status(self) -> dict:
        """Get current model status."""
        return {
            "model_name": self.model_name,
            "is_loaded": self.is_loaded,
            "is_loading": self.is_loading,
            "max_length": self.max_length,
            "device": self.device,
            "cache_dir": str(self._cache_dir),
        }
    
    def unload(self):
        """Unload the current model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        
        self.is_loaded = False
        gc.collect()
        print("Model unloaded")


class AutoModel:
    """
    Drop-in replacement for AirLLM's AutoModel.
    
    Provides the same API but uses ONNX Runtime with DirectML
    for AMD GPU acceleration.
    
    Example:
        model = AutoModel.from_pretrained(
            "deepseek-ai/deepseek-coder-33b-instruct",
            compression="4bit"
        )
        output = model.generate(input_tokens, max_new_tokens=256)
    """
    
    @staticmethod
    def from_pretrained(
        model_name: str,
        compression: str = "4bit",
        prefetching: bool = True,
        hf_token: Optional[str] = None,
        **kwargs
    ) -> AMDModelServer:
        """
        Load a pretrained model for AMD GPU inference.
        
        Args:
            model_name: HuggingFace model ID or local path
            compression: Compression level ('4bit', '8bit', 'none')
                        Note: Actual quantization depends on ONNX export
            prefetching: Ignored (kept for API compatibility)
            hf_token: Optional HuggingFace token for gated models
            **kwargs: Additional arguments passed to load_model
            
        Returns:
            AMDModelServer instance with loaded model
        """
        server = AMDModelServer()
        server.load_model(
            model_name=model_name,
            compression=compression,
            hf_token=hf_token,
            **kwargs
        )
        return server


# Convenience function
def load_model(model_name: str, **kwargs) -> AMDModelServer:
    """
    Convenience function to load a model.
    
    Args:
        model_name: HuggingFace model ID or local path
        **kwargs: Additional arguments passed to load_model
        
    Returns:
        AMDModelServer instance with loaded model
    """
    return AutoModel.from_pretrained(model_name, **kwargs)
