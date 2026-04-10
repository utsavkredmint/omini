import os
import time
import torch
import sounddevice as sd
import numpy as np
import ssl
import certifi
import threading
import queue
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
from deepgram import DeepgramClient
from deepgram.core.events import EventType
from omnivoice import OmniVoice
from voice_manager import VoiceManager

# macOS SSL Certificate Fix
os.environ['SSL_CERT_FILE'] = certifi.where()
ssl_context = ssl.create_default_context(cafile=certifi.where())

# Load API keys
load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not DEEPGRAM_API_KEY or not GROQ_API_KEY:
    print("❌ Error: Please set DEEPGRAM_API_KEY and GROQ_API_KEY in your .env file.")
    exit(1)

# =========================
# CONFIGURATION
# =========================
VOICE_ID = "reeta_voice"  # Change this to your preferred voice ID
SAMPLE_RATE_TTS = 24000
SAMPLE_RATE_STT = 16000

# KNOWLEDGE PROMPT (System Prompt)
SYSTEM_PROMPT = """
You are a helpful AI Voice Assistant. 
You answer questions based on the provided knowledge. 
Keep your answers concise and conversational, suitable for a voice bot.
Speak in the same language as the user (Hindi or English).

Knowledge:
- We are using OmniVoice for high-quality voice cloning.
- Our LLM is powered by Groq (LLaMA 3) for instant responses.
- Our STT is powered by Deepgram Nova-2 for ultra-fast transcription.
- This system is designed for calling bot applications.
"""

# =========================
# INITIALIZE MODELS
# =========================
print("🚀 Initializing engines...")

# Initialize Groq
groq_client = Groq(api_key=GROQ_API_KEY)

# Initialize OmniVoice
print("🎤 Loading OmniVoice model...")
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="cpu",
    dtype=torch.float32
)
manager = VoiceManager(model, voices_dir="voices")

# Global tracking variables
stt_start_time = None
is_speaking = False
speech_queue = queue.Queue()

# =========================
# PERFORMANCE LOGGING
# =========================
def log_metric(stage, message, duration=None, details=None):
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    prefix = f"[{timestamp}] [{stage}]"
    dur_str = f" | Time: {duration:.2f}s" if duration is not None else ""
    det_str = f" | {details}" if details else ""
    print(f"\033[94m{prefix}\033[0m {message}{dur_str}{det_str}")

# =========================
# WORKER THREAD (Non-blocking TTS/LLM)
# =========================
def bot_worker():
    """Background worker to handle LLM and TTS without blocking STT listener."""
    global is_speaking
    while True:
        try:
            user_text, stt_latency = speech_queue.get()
            if user_text is None: break
            
            is_speaking = True
            
            # --- LLM PHASE ---
            llm_start = time.perf_counter()
            log_metric("LLM", "Generating response...", details=f"Input: '{user_text}' ({len(user_text)} chars)")
            
            try:
                completion = groq_client.chat.completions.create(
                    model="llama3-8b-8192",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text}
                    ]
                )
                response_text = completion.choices[0].message.content
                llm_duration = time.perf_counter() - llm_start
                tokens = completion.usage.total_tokens if hasattr(completion, 'usage') else "N/A"
                log_metric("LLM", "Success", duration=llm_duration, details=f"Output: '{response_text[:50]}...' | Tokens: {tokens}")
            except Exception as e:
                log_metric("LLM", f"Error: {e}")
                response_text = "Mujhe maf kariye, main samajh nahi paya."
                is_speaking = False
                continue

            # --- TTS PHASE ---
            tts_start = time.perf_counter()
            log_metric("TTS", "Generating audio...", details=f"Output Chars: {len(response_text)}")
            
            try:
                audio_tensor, sr = manager.generate_audio(VOICE_ID, response_text)
                audio_np = audio_tensor.squeeze().cpu().numpy()
                tts_duration = time.perf_counter() - tts_start
                
                log_metric("TTS", "Audio Ready, playing...", duration=tts_duration)
                
                # Play audio (this blocks this worker thread, but NOT the main STT thread)
                sd.play(audio_np, SAMPLE_RATE_TTS)
                sd.wait()
                log_metric("BOT", "Finished speaking. Ready for next input.")
            except Exception as e:
                log_metric("TTS", f"Error: {e}")

            is_speaking = False
            speech_queue.task_done()
            
        except Exception as e:
            print(f"Worker Error: {e}")
            is_speaking = False

# Start the worker thread
thread = threading.Thread(target=bot_worker, daemon=True)
thread.start()

# =========================
# MAIN LOOP (STT)
# =========================
def main():
    global stt_start_time
    try:
        client = DeepgramClient(api_key=DEEPGRAM_API_KEY)

        with client.listen.v1.connect(
            model="nova-2",
            language="hi",
            encoding="linear16",
            sample_rate=SAMPLE_RATE_STT,
        ) as dg_connection:

            def on_message(self, result, **kwargs):
                global stt_start_time
                try:
                    if hasattr(result, 'channel'):
                        sentence = result.channel.alternatives[0].transcript
                        if len(sentence) == 0: return

                        # Track user start time
                        if stt_start_time is None:
                            stt_start_time = time.perf_counter()

                        if result.is_final:
                            stt_duration = time.perf_counter() - stt_start_time
                            log_metric("STT", "Final Transcript", duration=stt_duration, details=f"Text: '{sentence}'")
                            
                            # Reset for next sentence
                            stt_start_time = None
                            
                            # Put in queue for LLM/TTS processing
                            if not is_speaking:
                                speech_queue.put((sentence, stt_duration))
                            else:
                                log_metric("BOT", "User spoke while bot was speaking. Ignoring for now.", details=sentence)
                        else:
                            # Real-time feedback
                            print(f"\r👤 Listening: {sentence}", end="", flush=True)
                except Exception as e:
                    pass

            def on_error(self, error, **kwargs):
                log_metric("DEEPGRAM", f"Error: {error}")

            dg_connection.on(EventType.MESSAGE, on_message)
            dg_connection.on(EventType.ERROR, on_error)

            print("\n" + "="*50)
            print("✅ CALLING BOT IS ONLINE")
            print("Speak into your microphone. (Press Ctrl+C to exit)")
            print("="*50 + "\n")
            
            # Start microphone stream
            def callback(indata, frames, time, status):
                if status: print(status)
                # Only send audio to STT if bot is not speaking (optional simple echo suppression)
                if not is_speaking:
                    dg_connection.send_media(bytes(indata))

            with sd.RawInputStream(
                samplerate=SAMPLE_RATE_STT,
                blocksize=4000,
                channels=1,
                dtype="int16",
                callback=callback
            ):
                while True:
                    time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n👋 Stopping bot...")
    except Exception as e:
        print(f"❌ System Error: {e}")

if __name__ == "__main__":
    main()
