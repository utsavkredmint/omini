import torch
import torchaudio
from omnivoice import OmniVoice
from gpu_utils import get_device, get_dtype, log_device_info

# 1. Load Model (GPU Optimized)
log_device_info()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=get_device(),
    dtype=get_dtype()
)

# 2. Fast Processing: Trim reference audio to 5 seconds
# Long reference audio (like your 23s one) slows down CPU generations significantly.
REF_AUDIO_PATH = "/Users/utsav/Desktop/new/ElevenLabs_Text_to_Speech_audio.mp3"
audio_full, sr = torchaudio.load(REF_AUDIO_PATH)

# Slice first 5 seconds
REF_SECONDS = 5
audio_trimmed = audio_full[:, :sr * REF_SECONDS]

print(f"--- Processing started (Reference trimmed to {REF_SECONDS}s for speed) ---")

# 3. Generate
audio = model.generate(
    text="कृपया बताइए, पिछली सर्विस के बाद गाड़ी लगभग कितने किलोमीटर चली है?",
    ref_audio=(audio_trimmed, sr), 
    ref_text="प्राचीन भूमि एल्डोरिया में", # Using a shorter ref_text also helps
)

# 4. Save
torchaudio.save("out_fast.wav", audio[0], 24000)
print("--- Generation Complete! Saved as out_fast.wav ---")
