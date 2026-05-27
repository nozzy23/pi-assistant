import sounddevice as sd
import numpy as np
from openwakeword.model import Model

# Load your custom wake word model
print("[INIT] Loading wake word model...")
model = Model(wakeword_model_paths=["./wakeword.onnx"])
print("[INIT] Model loaded!")

# OpenWakeWord requires 16kHz mono audio
TARGET_RATE = 16000
TARGET_CHUNK = 1280   # 80ms at 16kHz

# Your mic records at 48kHz natively
MIC_RATE = 48000
MIC_DEVICE = 1
# We need to read enough samples at 48kHz to produce 1280 samples at 16kHz
MIC_CHUNK = int(TARGET_CHUNK * (MIC_RATE / TARGET_RATE))  # = 3840 samples

THRESHOLD = 0.5

print(f"[INFO] Mic at {MIC_RATE}Hz → resampling to {TARGET_RATE}Hz")
print(f"[READY] Listening for wake word... (threshold: {THRESHOLD})")
print("Press Ctrl+C to stop\n")

with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype='int16',
                     blocksize=MIC_CHUNK, device=MIC_DEVICE) as stream:
    while True:
        # Read raw audio from mic at 48kHz
        audio_chunk, _ = stream.read(MIC_CHUNK)
        audio_data = audio_chunk.flatten()
        
        # Fast nearest-neighbor downsample to 16kHz (same trick as the original repo)
        step = len(audio_data) / TARGET_CHUNK
        indices = np.arange(0, len(audio_data), step)[:TARGET_CHUNK].astype(int)
        resampled = audio_data[indices]
        
        # Run wake word detection
        prediction = model.predict(resampled)
        
        for wake_word_name, score in prediction.items():
            if score > 0.1:
                print(f"[SCORE] {wake_word_name}: {score:.3f}")
            
            if score > THRESHOLD:
                print(f"\n🎯 WAKE WORD DETECTED! ({wake_word_name}: {score:.3f})\n")
