import torch

def get_device():
    """Detects the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def get_dtype():
    """Returns the optimal dtype for the current device."""
    if torch.cuda.is_available():
        # bfloat16 is better for A100/H100/30xx/40xx
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32

def log_device_info():
    """Logs the device and dtype being used."""
    device = get_device()
    dtype = get_dtype()
    print(f"🚀 Using Device: {device.upper()}")
    print(f"💎 Using Dtype: {dtype}")
    if device == "cuda":
        print(f"🖥️ GPU: {torch.cuda.get_device_name(0)}")
