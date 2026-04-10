import os
import torch
import torchaudio
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import VoiceClonePrompt
from gpu_utils import get_device, get_dtype, log_device_info

class VoiceManager:
    def __init__(self, model: OmniVoice = None, voices_dir: str = "voices"):
        self.model = model
        self.voices_dir = voices_dir
        os.makedirs(self.voices_dir, exist_ok=True)

    def set_model(self, model: OmniVoice):
        self.model = model

    def save_voice(self, name: str, ref_audio: str, ref_text: str = None):
        """
        Clones a voice and saves it as a .pt file (This is your Voice ID).
        """
        if not self.model:
            raise ValueError("Model not set. Use set_model() or pass a model to __init__.")
        
        print(f"--- Cloning and Saving Voice ID: {name} ---")
        prompt = self.model.create_voice_clone_prompt(
            ref_audio=ref_audio,
            ref_text=ref_text
        )
        
        filepath = os.path.join(self.voices_dir, f"{name}.pt")
        torch.save(prompt, filepath)
        print(f"Voice '{name}' saved successfully. You can now use this ID anywhere.")
        return name

    def load_voice(self, name: str):
        """
        Loads a saved voice by its ID (name).
        """
        filepath = os.path.join(self.voices_dir, f"{name}.pt")
        if not os.path.exists(filepath):
            # Try searching in the directory if the name was passed without .pt
            if not filepath.endswith(".pt"):
                filepath += ".pt"
            
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Voice ID '{name}' not found in {self.voices_dir}")
        
        prompt = torch.load(filepath)
        
        # Ensure prompt tensors are moved to the same device as the model
        if self.model:
            device = self.model.device
            if hasattr(prompt, 'ref_audio_tokens') and prompt.ref_audio_tokens is not None:
                prompt.ref_audio_tokens = prompt.ref_audio_tokens.to(device)
        
        return prompt

    def generate_audio(self, voice_id: str, text: str):
        """
        Generates audio tensor directly using a Voice ID.
        Returns: (Audio Tensor, Sample Rate)
        """
        if not self.model:
            raise ValueError("Model not set.")
        
        prompt = self.load_voice(voice_id)
        
        # Generation
        audio = self.model.generate(
            text=text,
            voice_clone_prompt=prompt
        )
        return audio[0], 24000

    def generate_with_id(self, voice_id: str, text: str, output_path: str = "output.wav"):
        """
        One-stop simple method to generate TTS using a Voice ID.
        """
        if not self.model:
            raise ValueError("Model not set.")
        
        print(f"Generating audio using Voice ID: {voice_id}...")
        prompt = self.load_voice(voice_id)
        
        audio = self.model.generate(
            text=text,
            voice_clone_prompt=prompt
        )
        
        torchaudio.save(output_path, audio[0], 24000)
        print(f"Successfully generated: {output_path}")
        return output_path

    def list_voices(self):
        """
        Returns all available Voice IDs.
        """
        return [f.replace(".pt", "") for f in os.listdir(self.voices_dir) if f.endswith(".pt")]

if __name__ == "__main__":
    # Example: How to use it in any script
    
    # 1. Initialize OmniVoice (only once)
    log_device_info()
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=get_device(),
        dtype=get_dtype()
    )
    
    # 2. Use VoiceManager
    manager = VoiceManager(model, voices_dir="voices")
    
    # List all available IDs (like ElevenLabs dashboard)
    available_voices = manager.list_voices()
    print(f"Available Voice IDs: {available_voices}")
    
    if "reeta_voice" in available_voices:
        # 3. Simple TTS call using ID
        manager.generate_with_id(
            voice_id="reeta_voice",
            text="हेलो, यह मेरी क्लोन की हुई आवाज़ है जिसे मैं अब बार-बार इस्तेमाल कर सकता हूँ।",
            output_path="testing_voice_id.wav"
        )
    else:
        print("Please run the cloning part first to save 'reeta_voice'.")






