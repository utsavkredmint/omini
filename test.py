import torch
import torchaudio
from omnivoice import OmniVoice
from gpu_utils import get_device, get_dtype, log_device_info

log_device_info()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=get_device(),
    dtype=get_dtype()
)

audio = model.generate(
    text="कृपया बताइए, पिछली सर्विस के बाद गाड़ी लगभग कितने किलोमीटर चली है?",
    ref_audio="/Users/utsav/Desktop/new/ElevenLabs_Text_to_Speech_audio.mp3",
    ref_text="प्राचीन भूमि एल्डोरिया में, जहाँ आकाश रहस्यमय रंगों से रंगे हुए थे और जंगल पुराने रहस्यों को फुसफुसाते थे, वहाँ ज़ेफिरोस नाम का एक ड्रैगन रहता था। मानव हृदयों में आतंक भरने वाली डरावनी ड्रैगन की कहानियों के विपरीत, ज़ेफिरोस एक अद्भुत और बुद्धिमान प्राणी था, जिसे उसके अस्तित्व को जानने वाले सभी लोग पूजते थे।",
) # audio is a list of `torch.Tensor` with shape (1, T) at 24 kHz.

# If you don't want to input `ref_text` manually, you can directly omit the `ref_text`.
# The model will use Whisper ASR to auto-transcribe it.

torchaudio.save("out.wav", audio[0], 24000)