import sounddevice as sd
import numpy as np
import wave
import subprocess
import re
import ollama
from openwakeword.model import Model

def find_device_by_name(name_substring, kind="input"):
    """Search audio devices for one whose name contains the substring

    Args:
        name_substring: Text to look for in the device name (case-insensitive)
        kind: 'input' to find mics, 'output' to find speakers
    
    Returns:
        The device index (int), or None if not found
    """
    devices = sd.query_devices()
    name_substring = name_substring.lower()

    for idx, dev in enumerate(devices):
        if name_substring not in dev["name"].lower():
            continue
        if kind == "input" and dev["max_input_channels"] > 0:
            return idx
        elif kind == "output" and dev["max_output_channels"] > 0:
            return idx

    return None

# === AUDIO SETTINGS ===
MIC_RATE = 48000                  # Native rate your mic supports
SPEAKER_RATE = 48000              # Native rate your speaker supports
PIPER_OUTPUT_RATE = 22050         # Rate Piper outputs (from voice model config)

# Resolve devices by name (more robust than hardcore indices)
# === DIAGNOSTIC: print all audio devices on startup ===

MIC_DEVICE = find_device_by_name("PnP", kind="input")
SPEAKER_DEVICE = find_device_by_name("Composite", kind="output")

# Show which devices got picked
if MIC_DEVICE is not None:
    print(f"[AUDIO] Resolved mic: index {MIC_DEVICE} = {sd.query_devices(MIC_DEVICE)['name']}")
if SPEAKER_DEVICE is not None:
    print(f"[AUDIO] Resolved speaker: index {SPEAKER_DEVICE} = {sd.query_devices(SPEAKER_DEVICE)['name']}")

if MIC_DEVICE is None:
    raise RuntimeError("Could not find USB microphone")
if SPEAKER_DEVICE is None:
    raise RuntimeError("Could not find the USB speaker")

print(f"[AUDIO] mic at index {MIC_DEVICE}, Speaker at index {SPEAKER_DEVICE}")

# === WAKE WORD SETTINGS ===
WAKEWORD_TARGET_RATE = 16000      # OpenWakeWord requires this
WAKEWORD_CHUNK = 1280             # 80ms at 16kHz
WAKEWORD_MIC_CHUNK = int(WAKEWORD_CHUNK * (MIC_RATE / WAKEWORD_TARGET_RATE))  # 3840
WAKEWORD_THRESHOLD = 0.5

# === RECORDING SETTINGS ===
SILENCE_THRESHOLD = 0.015         # Below this volume = "silence"
SILENCE_DURATION = 1.5            # Seconds of silence before stopping
MAX_RECORD_TIME = 30.0            # Safety cap
CHUNK_DURATION = 0.05             # Check audio every 50ms
RECORD_CHUNK = int(MIC_RATE * CHUNK_DURATION)  # samples per chunk

# === LLM SETTINGS ===
LLM_MODEL = "gemma3:1b"
LLM_SYSTEM_PROMPT = """You are a helpful voice assistant running on a Raspberry Pi. 
Keep responses short, conversational, and natural — like you're speaking out loud. 
Avoid lists, markdown, or special formatting. Aim for 1-3 sentences."""

# === FILE PATHS ===
WAKEWORD_MODEL_PATH = "./wakeword.onnx"
OUTPUT_WAV = "recording.wav"
WHISPER_BINARY = "./whisper.cpp/build/bin/whisper-cli"
WHISPER_MODEL = "./whisper.cpp/models/ggml-base.en.bin"
PIPER_BINARY = "./piper/piper"
PIPER_VOICE_MODEL = "./piper/en_GB-semaine-medium.onnx"

def beep():
    """Play a quick acknowledgment beep so user knows we heard the wake word."""
    duration = 0.15           # seconds
    frequency = 880           # Hz (musical note A5)
    
    # Generate a sine wave at speaker's native rate
    t = np.linspace(0, duration, int(SPEAKER_RATE * duration), False)
    wave_data = np.sin(2 * np.pi * frequency * t) * 0.3   # 0.3 = volume
    audio = (wave_data * 32767).astype(np.int16)
    
    sd.play(audio, SPEAKER_RATE, device=SPEAKER_DEVICE)
    sd.wait()


def listen_for_wakeword(model):
    """Open mic and listen continuously until wake word is detected."""
    print("[LISTENING] say the wake word...")

    WAKE_CONFIRM_FRAMES = 3
    consecutive_hits = 0

    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype='int16', 
                        blocksize=WAKEWORD_MIC_CHUNK, device=MIC_DEVICE) as stream:
        while True:
            audio_chunk, _ = stream.read(WAKEWORD_MIC_CHUNK)
            audio_data = audio_chunk.flatten()

            # Resample 48KHz -> 16KHz
            step = len(audio_data) / WAKEWORD_CHUNK
            indices = np.arange(0, len(audio_data), step)[:WAKEWORD_CHUNK].astype(int)
            resampled = audio_data[indices]

            prediction = model.predict(resampled)
            # Check wake word with sustained-detection filter
            triggered = False
            for name, score in prediction.items():
                if score > WAKEWORD_THRESHOLD:
                    consecutive_hits += 1
                    if consecutive_hits >= WAKE_CONFIRM_FRAMES:
                        print(f"[WAKE] Detected! ({name}: {score:.3f}, hits: {consecutive_hits})")
                        return
                    triggered = True
            # If no wake word in this frame, reset the counter
            if not triggered:
                consecutive_hits = max(0, consecutive_hits - 1)

def record_until_silence():
    """Record audio from mic until 1.5s of silence, return the audio buffer."""
    print("[RECORDING] Speak now...")
    
    buffer = []                    # collected audio chunks
    silent_chunks = 0              # how many consecutive silent chunks we've seen
    recorded_chunks = 0            # total chunks recorded so far
    
    # How many silent chunks in a row equals "stopped talking"
    silence_chunk_threshold = int(SILENCE_DURATION / CHUNK_DURATION)  # 30
    max_chunks = int(MAX_RECORD_TIME / CHUNK_DURATION)                # 600
    
    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype='int16',
                         blocksize=RECORD_CHUNK, device=MIC_DEVICE) as stream:
        while recorded_chunks < max_chunks:
            audio_chunk, _ = stream.read(RECORD_CHUNK)
            buffer.append(audio_chunk.copy())
            recorded_chunks += 1
            
            # Skip silence detection for the first few chunks 
            # (gives the user time to start talking)
            if recorded_chunks < 5:
                continue
            
            # Measure how loud this chunk is
            volume = np.linalg.norm(audio_chunk) / np.sqrt(len(audio_chunk))
            normalized_volume = volume / 32767  # convert int16 range to 0.0-1.0
            
            if normalized_volume < SILENCE_THRESHOLD:
                silent_chunks += 1
                if silent_chunks >= silence_chunk_threshold:
                    print(f"[RECORDING] Silence detected, stopping.")
                    break
            else:
                silent_chunks = 0   # reset counter when sound returns
    
    # Combine all the chunks into one continuous audio array
    audio_data = np.concatenate(buffer, axis=0).flatten()
    print(f"[RECORDING] Captured {len(audio_data) / MIC_RATE:.1f} seconds")
    return audio_data

def save_wav(audio_data, filename):
    """Write audio data to a .wav file that Whisper can read."""
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)              # mono
        wf.setsampwidth(2)              # 2 bytes = 16-bit audio
        wf.setframerate(MIC_RATE)       # 48000 Hz
        wf.writeframes(audio_data.tobytes())
    print(f"[SAVED] {filename}")

def transcribe(wav_path):
    """Run whisper-cli on a WAV file and return the transcribed text."""
    print("[TRANSCRIBE] Processing audio...")
    
    # Run whisper-cli as a subprocess
    result = subprocess.run(
        [WHISPER_BINARY, "-m", WHISPER_MODEL, "-f", wav_path],
        capture_output=True,
        text=True,
        timeout=60
    )
    
    # Check if whisper-cli succeeded
    if result.returncode != 0:
        print(f"[TRANSCRIBE] Error: {result.stderr}")
        return ""
    
    # Whisper writes transcription to stderr (yes, really), not stdout
    # Each transcribed line looks like: "[00:00:00.000 --> 00:00:01.500]   text here"
    output = result.stdout
    
    # Extract just the spoken text from each timestamp line
    transcript_lines = []
    for line in output.splitlines():
        # Match lines starting with [HH:MM:SS.mmm --> ...
        match = re.match(r'\[\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}\]\s*(.*)', line)
        if match:
            transcript_lines.append(match.group(1).strip())
    
    transcript = " ".join(transcript_lines).strip()
    # Remove Whisper's annotation tags (anything in [brackets] or (parentheses))
    transcript = re.sub(r'\[.*?\]', '', transcript)
    transcript = re.sub(r'\(.*?\)', '', transcript)
    transcript = transcript.strip()  

    if not transcript:
        print("[TRANSCRIBE] No speech detected")
        return ""

    print(f"[TRANSCRIBE] Heard: \"{transcript}\"")
    return transcript

def ask_llm(user_text):
    """Send user text to Ollama and return the LLM Response"""
    if not user_text or not user_text.strip():
        print("[LLM] no input provided, skipping")
        return ""
    print(f"[LLM] Thinking...")

    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_text}
            ]
        )
        reply = response.message.content.strip()
        print(f"[LLM] Reply: \"{reply}\"")
        return reply

    except Exception as e:
        print(f"[LLM] Error: {e}")
        return "Sorry, I couldn't process that."

def speak(text):
    """Convert text to speech using Piper and play through the speaker."""
    if not text or not text.strip():
        return
    
    print("[SPEAK] Generating audio...")

    try:
        # Pipe text into Piper, get WAV audion on stdout
        result = subprocess.run(
            [PIPER_BINARY, "--model", PIPER_VOICE_MODEL, "--output_file", "-"],
            input=text.encode(),
            capture_output=True,
            timeout=30
        )

        if result.returncode != 0:
            print(f"[SPEAK] Piper error: {result.stderr.decode()}")
            return
        
        # Piper's stdout is raw WAV bytes - parse them
        wav_bytes = result.stdout

        # Skip the 44-byte QAV header, rest is int16 PCM audio
        audio = np.frombuffer(wav_bytes[44:], dtype=np.int16)

        # Resample 22050 Hz → 48000 Hz for our speaker
        step = PIPER_OUTPUT_RATE / SPEAKER_RATE
        indices = np.arange(0, len(audio), step).astype(int)
        indices = indices[indices < len(audio)]
        resampled = audio[indices]

        # Play through Speaker
        print("[SPEAK] Playing...")
        sd.play(resampled, SPEAKER_RATE, device=SPEAKER_DEVICE)
        sd.wait()

    except subprocess.TimeoutExpired:
        print("[SPEAK] Piper timed out")
    except Exception as e:
        print(f"[SPEAK] Error: {e}")


def main():
    """Main loop: listen → wake word → beep → record → transcribe → ask LLM -> speak -> repeat."""
    print("[INIT] Loading wake word model...")
    model = Model(wakeword_model_paths=[WAKEWORD_MODEL_PATH])
    print("[INIT] Ready!\n")
    
    try:
        while True:
            listen_for_wakeword(model)
            beep()
            audio_data = record_until_silence()
            save_wav(audio_data, OUTPUT_WAV)
            text = transcribe(OUTPUT_WAV)
            reply = ask_llm(text)
            speak(reply)
            print("[DONE] Back to listening...\n")
    except KeyboardInterrupt:
        print("\n[EXIT] Goodbye!")

if __name__ == "__main__":
    main()