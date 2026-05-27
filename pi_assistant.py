import sounddevice as sd
import numpy as np
import wave
import subprocess
import re
from openwakeword.model import Model

# === AUDIO SETTINGS ===
MIC_DEVICE = 1                    # USB mic (index 1)
SPEAKER_DEVICE = 2                # USB speaker (index 2)
MIC_RATE = 48000                  # Native rate your mic supports
SPEAKER_RATE = 48000              # Native rate your speaker supports

# === WAKE WORD SETTINGS ===
WAKEWORD_TARGET_RATE = 16000      # OpenWakeWord requires this
WAKEWORD_CHUNK = 1280             # 80ms at 16kHz
WAKEWORD_MIC_CHUNK = int(WAKEWORD_CHUNK * (MIC_RATE / WAKEWORD_TARGET_RATE))  # 3840
WAKEWORD_THRESHOLD = 0.5

# === RECORDING SETTINGS ===
SILENCE_THRESHOLD = 0.006         # Below this volume = "silence"
SILENCE_DURATION = 1.5            # Seconds of silence before stopping
MAX_RECORD_TIME = 30.0            # Safety cap
CHUNK_DURATION = 0.05             # Check audio every 50ms
RECORD_CHUNK = int(MIC_RATE * CHUNK_DURATION)  # samples per chunk

# === FILE PATHS ===
WAKEWORD_MODEL_PATH = "./wakeword.onnx"
OUTPUT_WAV = "recording.wav"
WHISPER_BINARY = "./whisper.cpp/build/bin/whisper-cli"
WHISPER_MODEL = "./whisper.cpp/models/ggml-base.en.bin"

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
    print("[LISTENING] Say the wake word...")
    
    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype='int16',
                         blocksize=WAKEWORD_MIC_CHUNK, device=MIC_DEVICE) as stream:
        while True:
            audio_chunk, _ = stream.read(WAKEWORD_MIC_CHUNK)
            audio_data = audio_chunk.flatten()
            
            # Resample 48kHz → 16kHz using nearest-neighbor
            step = len(audio_data) / WAKEWORD_CHUNK
            indices = np.arange(0, len(audio_data), step)[:WAKEWORD_CHUNK].astype(int)
            resampled = audio_data[indices]
            
            # Run prediction
            prediction = model.predict(resampled)
            
            for name, score in prediction.items():
                if score > WAKEWORD_THRESHOLD:
                    print(f"[WAKE] Detected! ({name}: {score:.3f})")
                    return    # exit the function — wake word was heard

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
    print(f"[TRANSCRIBE] Heard: \"{transcript}\"")
    return transcript

def main():
    """Main loop: listen → wake word → beep → record → save → transcribe → repeat."""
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
            print("[DONE] Back to listening...\n")
    except KeyboardInterrupt:
        print("\n[EXIT] Goodbye!")

if __name__ == "__main__":
    main()