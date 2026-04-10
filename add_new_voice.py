import sys
import torch
from omnivoice import OmniVoice
from voice_manager import VoiceManager
from gpu_utils import get_device, get_dtype, log_device_info

def main():
    if len(sys.argv) < 3:
        print("Usage: python add_new_voice.py <voice_id_name> <path_to_audio_file>")
        print("Example: python add_new_voice.py my_friend_voice ./friend_sample.wav")
        return

    voice_name = sys.argv[1]
    audio_path = sys.argv[2]

    print(f"--- Adding New Voice ID: {voice_name} ---")

    # 1. Initialize Model (Clone process requires the model)
    log_device_info()
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=get_device(),
        dtype=get_dtype()
    )

    # 2. Use VoiceManager to save
    manager = VoiceManager(model, voices_dir="voices")
    
    try:
        manager.save_voice(voice_name, audio_path)
        print(f"\n✅ Success! Voice ID '{voice_name}' is now ready to use.")
        print(f"You can now see it in 'interactive_tts.py' or use it in any script.")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
