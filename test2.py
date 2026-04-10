import torch
import torchaudio
import sounddevice as sd
from omnivoice import OmniVoice
from gpu_utils import get_device, get_dtype, log_device_info

log_device_info()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=get_device(),
    dtype=get_dtype()
)

SAMPLE_RATE = 24000

def speak_chunk(text_chunk):
    audio = model.generate(
        text=text_chunk,
        ref_audio="/Users/utsav/Desktop/new/ElevenLabs_Text_to_Speech_audio.mp3",
        ref_text="प्राचीन भूमि एल्डोरिया में, जहाँ आकाश रहस्यमय रंगों से रंगे हुए थे और जंगल पुराने रहस्यों को फुसफुसाते थे, वहाँ ज़ेफिरोस नाम का एक ड्रैगन रहता था। मानव हृदयों में आतंक भरने वाली डरावनी ड्रैगन की कहानियों के विपरीत, ज़ेफिरोस एक अद्भुत और बुद्धिमान प्राणी था, जिसे उसके अस्तित्व को जानने वाले सभी लोग पूजते थे।"
    )
    
    audio_np = audio[0].squeeze().cpu().numpy()
    
    # 🔊 Play instantly
    sd.play(audio_np, SAMPLE_RATE)
    sd.wait()


# Simulating live typing
text_stream = [
    "प्राचीन भूमि एल्डोरिया में,",
    "जहाँ आकाश रहस्यमय रंगों से रंगे हुए थे,",
    "और जंगल पुराने रहस्यों को फुसफुसाते थे।"
]

for chunk in text_stream:
    speak_chunk(chunk)