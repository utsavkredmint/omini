# OmniVoice Calling Bot

A real-time conversational AI voice bot with cloned voices using OmniVoice, Deepgram (STT), and Groq (LLM).

## Features
- **Low Latency STT**: Deepgram Nova-2 for real-time speech-to-text.
- **Fast Reasoning**: Groq LLaMA 3 for instant responses.
- **High Quality TTS**: OmniVoice for high-fidelity cloned voices.
- **Performance Metrics**: Real-time tracking of STT, LLM, and TTS latencies.

## Setup

1. **API Keys**: Add your keys to the `.env` file:
   ```env
   DEEPGRAM_API_KEY=your_key
   GROQ_API_KEY=your_key
   HF_TOKEN=your_hf_token
   ```

2. **Run the Bot**:
   ```bash
   python voice_bot.py
   ```

## Files
- `voice_bot.py`: Main bot logic with multithreading and metrics.
- `voice_manager.py`: Utilities for loading and managing cloned voices.
- `voices/`: Directory for saved voice embeddings (`.pt` files).
