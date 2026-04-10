import torch
from voice_manager import VoiceManager
from omnivoice import OmniVoice
from gpu_utils import get_device, get_dtype, log_device_info
# 1. Setup
log_device_info()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=get_device(),
    dtype=get_dtype()
)
manager = VoiceManager(model, voices_dir="voices")

# 2. Just use the ID!
manager.generate_with_id("reeta_voice", "SIP से जुड़ा अनुरोध सफलतापूर्वक दर्ज हो गया है।", "output.wav")
