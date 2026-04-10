import sys
import torch
from omnivoice import OmniVoice
from voice_manager import VoiceManager

def main():
    if len(sys.argv) < 3:
        print("Usage: python simple_tts.py <voice_id> <text> [output_path]")
        print("Example: python simple_tts.py reeta_voice 'नमस्ते, कैसे हैं आप?'")
        return

    voice_id = sys.argv[1]
    text = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else f"output_{voice_id}.wav"

    print("--- OmniVoice Simple TTS ---")
    print(f"Loading Model and Voice ID: {voice_id}...")

    # Initialize model
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map="cpu",
        dtype=torch.float32
    )

    # Use VoiceManager to handle IDs
    manager = VoiceManager(model, voices_dir="voices")
    
    try:
        manager.generate_with_id(voice_id, text, output_path)
    except FileNotFoundError:
        print(f"Error: Voice ID '{voice_id}' not found. Make sure it exists in the 'voices/' folder.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
