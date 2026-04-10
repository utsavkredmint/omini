import os
from dotenv import load_dotenv
from deepgram import DeepgramClient

load_dotenv()
key = os.getenv("DEEPGRAM_API_KEY")
print(f"Key loaded: {bool(key)}")

try:
    print("Attempting init with api_key=...")
    client = DeepgramClient(api_key=key)
    print("Success!")
except Exception as e:
    print(f"Failed with api_key=...: {e}")

try:
    print("Attempting init with no args...")
    client = DeepgramClient()
    print("Success!")
except Exception as e:
    print(f"Failed with no args: {e}")
