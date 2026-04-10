import os
import torch
import sounddevice as sd
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.status import Status
from omnivoice import OmniVoice
from voice_manager import VoiceManager
from gpu_utils import get_device, get_dtype, log_device_info

console = Console()

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    clear_screen()
    console.print(Panel.fit("[bold blue]OmniVoice[/bold blue] - [bold green]Live Typing System[/bold green]", border_style="blue"))
    
    # 1. Initialize Model
    log_device_info()
    with Status("[bold yellow]Initializing OmniVoice Model... (Wait for it)", console=console) as status:
        model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map=get_device(),
            dtype=get_dtype()
        )
        manager = VoiceManager(model, voices_dir="voices")
        status.update("[bold green]Model Loaded Successfully!")

    # 2. Select Voice ID
    available_voices = manager.list_voices()
    if not available_voices:
        console.print("[bold red]No Voice IDs found in 'voices/' folder. Please run a clone script first.[/bold red]")
        return

    console.print(f"\n[bold cyan]Available Voice IDs:[/bold cyan] {', '.join(available_voices)}")
    
    current_voice = "reeta_voice" if "reeta_voice" in available_voices else available_voices[0]
    current_voice = Prompt.ask("\n[bold yellow]Select Voice ID[/bold yellow]", choices=available_voices, default=current_voice)

    clear_screen()
    console.print(Panel(f"[bold green]Live Typing Active[/bold green]\n[cyan]Voice ID: [bold white]{current_voice}[/bold white][/cyan]\n[dim]Press Ctrl+C to exit[/dim]", title="Control Panel"))

    # 3. Interactive Loop
    try:
        while True:
            text = Prompt.ask(f"\n[bold white]Type something[/bold white]")
            
            if not text.strip():
                continue

            with Status(f"[bold yellow]Generating voice for: {current_voice}...", console=console):
                try:
                    audio_tensor, sample_rate = manager.generate_audio(current_voice, text)
                    audio_np = audio_tensor.squeeze().cpu().numpy()
                except Exception as e:
                    console.print(f"[bold red]Error generating audio: {e}[/bold red]")
                    continue

            console.print(f"🔊 [italic blue]Playing...[/italic blue]")
            sd.play(audio_np, sample_rate)
            sd.wait() # Wait for audio to finish playing
            
    except KeyboardInterrupt:
        console.print("\n\n[bold red]Stopping Live Typing System... Goodbye![/bold red]")

if __name__ == "__main__":
    main()
