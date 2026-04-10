import torch
import torchaudio
import sounddevice as sd
import keyboard
import time
from omnivoice import OmniVoice
from gpu_utils import get_device, get_dtype, log_device_info

# =========================
# LOAD MODEL (GPU Optimized)
# =========================
log_device_info()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=get_device(),
    dtype=get_dtype()
)

SAMPLE_RATE = 24000

# =========================
# SETTINGS
# =========================
buffer = ""
last_time = time.time()
CHUNK_DELAY = 1.0   # seconds (controls latency)

REF_AUDIO = "/Users/utsav/Desktop/new/ElevenLabs_Text_to_Speech_audio.mp3"
REF_TEXT = "प्राचीन भूमि एल्डोरिया में, जहाँ आकाश रहस्यमय रंगों से रंगे हुए थे और जंगल पुराने रहस्यों को फुसफुसाते थे, वहाँ ज़ेफिरोस नाम का एक ड्रैगन रहता था। मानव हृदयों में आतंक भरने वाली डरावनी ड्रैगन की कहानियों के विपरीत, ज़ेफिरोस एक अद्भुत और बुद्धिमान प्राणी था, जिसे उसके अस्तित्व को जानने वाले सभी लोग पूजते थे।"

# =========================
# SPEAK FUNCTION
# =========================
def speak(text):
    if not text.strip():
        return
    
    print(f"\n🔊 Speaking: {text}\n")
    
    audio = model.generate(
        text=text,
        ref_audio=REF_AUDIO,
        ref_text=REF_TEXT
    )

    audio_np = audio[0].squeeze().cpu().numpy()
    
    sd.play(audio_np, SAMPLE_RATE)
    sd.wait()

# =========================
# MAIN LOOP (LIVE TYPING)
# =========================
print("🎤 Start typing... (Press ESC to exit)\n")

while True:
    event = keyboard.read_event()
    
    if event.event_type == keyboard.KEY_DOWN:
        
        if event.name == "esc":
            print("\n❌ Exiting...")
            break
        
        elif event.name == "space":
            buffer += " "
        
        elif event.name == "enter":
            speak(buffer)
            buffer = ""
        
        elif len(event.name) == 1:
            buffer += event.name
        
        # ⏱ Auto trigger every few seconds
        current_time = time.time()
        if current_time - last_time > CHUNK_DELAY and len(buffer.split()) >= 5:
            speak(buffer)
            buffer = ""
            last_time = current_time

        print(f"\r✍️ {buffer}", end="")