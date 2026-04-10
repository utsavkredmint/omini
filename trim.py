# import torchaudio

# waveform, sr = torchaudio.load("/Users/utsav/Desktop/new/ElevenLabs_Text_to_Speech_audio.mp3")

# # Keep only first 10 seconds
# trimmed = waveform[:, :sr * 10]

# torchaudio.save("ref_trimmed.wav", trimmed, sr)
import os
import torch
import torchaudio
from omnivoice import OmniVoice

from dotenv import load_dotenv

load_dotenv()
# HF_TOKEN is now loaded from .env

# =========================
# CONFIG
# =========================
MODEL_NAME = "k2-fsa/OmniVoice"
REF_AUDIO_PATH = "/Users/utsav/Desktop/new/ElevenLabs_Text_to_Speech_audio.mp3"
TRIMMED_AUDIO_PATH = "ref_trimmed.wav"
OUTPUT_AUDIO_PATH = "out.wav"

TEXT_TO_GENERATE = "कृपया बताइए, पिछली सर्विस के बाद गाड़ी लगभग कितने किलोमीटर चली है?"

# =========================
# DEVICE SETUP
# =========================
if torch.backends.mps.is_available():
    DEVICE = "mps"   # Apple Silicon GPU
    DTYPE = torch.float16
elif torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
else:
    DEVICE = "cpu"
    DTYPE = torch.float32

print(f"Using device: {DEVICE}, dtype: {DTYPE}")

# =========================
# STEP 1: TRIM AUDIO (10 sec)
# =========================
def trim_audio(input_path, output_path, max_seconds=10):
    waveform, sr = torchaudio.load(input_path)

    max_samples = sr * max_seconds
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
        print(f"Trimmed audio to {max_seconds} seconds")
    else:
        print("Audio already short enough")

    torchaudio.save(output_path, waveform, sr)
    return output_path

# =========================
# STEP 2: LOAD MODEL
# =========================
def load_model():
    print("Loading OmniVoice model...")
    model = OmniVoice.from_pretrained(
        MODEL_NAME,
        device_map=DEVICE,
        dtype=DTYPE
    )
    print("Model loaded successfully")
    return model

# =========================
# STEP 3: GENERATE AUDIO
# =========================
def generate_speech(model, text, ref_audio_path):
    print("Generating speech...")

    audio = model.generate(
        text=text,
        ref_audio=ref_audio_path,
        language="hi"
        # DO NOT pass ref_text (auto-transcribe for better accuracy)
    )

    print("Speech generation completed")
    return audio

# =========================
# STEP 4: SAVE OUTPUT
# =========================
def save_audio(audio_tensor, output_path, sample_rate=24000):
    torchaudio.save(output_path, audio_tensor, sample_rate)
    print(f"Saved output to: {output_path}")

# =========================
# MAIN PIPELINE
# =========================
def main():
    try:
        # Step 1: Trim reference audio
        trimmed_audio = trim_audio(REF_AUDIO_PATH, TRIMMED_AUDIO_PATH)

        # Step 2: Load model
        model = load_model()

        # Step 3: Generate speech
        audio = generate_speech(model, TEXT_TO_GENERATE, trimmed_audio)

        # Step 4: Save output
        save_audio(audio[0], OUTPUT_AUDIO_PATH)

    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()