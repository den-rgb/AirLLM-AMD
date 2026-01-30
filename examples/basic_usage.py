"""
AirLLM-AMD Basic Usage Example

This example shows how to load a model and generate text on AMD GPUs.
"""

from airllm_amd import AutoModel, check_directml_available, get_system_info

def main():
    # Print system info
    print("System Information:")
    print("-" * 40)
    for key, value in get_system_info().items():
        print(f"  {key}: {value}")
    print()
    
    # Check DirectML availability
    if not check_directml_available():
        print("Warning: DirectML not available, will use CPU")
        print("Install with: pip install onnxruntime-directml")
    else:
        print("DirectML is available!")
    
    print()
    print("Loading model (first run will convert to ONNX)...")
    print("This may take 10-30 minutes for large models.")
    print()
    
    # Load model
    # Options:
    # - "deepseek-ai/deepseek-coder-33b-instruct"  (33B, needs 16GB VRAM)
    # - "deepseek-ai/deepseek-coder-6.7b-instruct" (6.7B, needs 8GB VRAM)
    # - "Qwen/Qwen2.5-Coder-7B-Instruct"           (7B, needs 8GB VRAM)
    # - "Qwen/Qwen2.5-Coder-1.5B-Instruct"         (1.5B, needs 4GB VRAM)
    
    model = AutoModel.from_pretrained(
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",  # Start with small model for testing
        compression="4bit"
    )
    
    # Simple generation
    print("\n" + "="*60)
    print("Example 1: Simple Generation")
    print("="*60)
    
    prompt = "Write a Python function to calculate the factorial of a number:"
    print(f"Prompt: {prompt}\n")
    
    output = model.generate(
        prompt,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9
    )
    
    print(f"Output:\n{output}")
    
    # Chat format
    print("\n" + "="*60)
    print("Example 2: Chat Format")
    print("="*60)
    
    messages = [
        {"role": "user", "content": "What is a decorator in Python?"},
    ]
    
    chat_prompt = model.format_chat_prompt(
        messages,
        system_prompt="You are a helpful programming assistant. Be concise."
    )
    
    output = model.generate(chat_prompt, max_new_tokens=256)
    print(f"Response:\n{output}")
    
    # Streaming (simulated)
    print("\n" + "="*60)
    print("Example 3: Streaming Output")
    print("="*60)
    
    prompt = "List 5 tips for writing clean Python code:"
    print(f"Prompt: {prompt}\n")
    print("Response: ", end="", flush=True)
    
    for chunk in model.generate_stream(prompt, max_new_tokens=200):
        print(chunk, end="", flush=True)
    
    print("\n")
    
    # Model status
    print("="*60)
    print("Model Status")
    print("="*60)
    for key, value in model.get_status().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
