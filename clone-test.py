from voice_manager import VoiceManager
from omnivoice import OmniVoice

import torch
# 1. Setup
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="cpu",
    dtype=torch.float32
)
manager = VoiceManager(model, voices_dir="voices")

# 2. Just use the ID!
manager.generate_with_id("reeta_voice", "बहुत बढ़िया जी… धन्यवाद आपका समय देने के लिए…", "output.wav")
