"""
Standalone microphone test - records 5 seconds and reports volume.

Run from project root: python3 tests/test_mic.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sounddevice as sd
import numpy as np
from pi_assistant import MIC_DEVICE, MIC_RATE

print(f"Mic device: {MIC_DEVICE}")
print(f"Sample rate: {MIC_RATE}")
print(f"Recording 5 seconds... TALK NOW")

duration = 5
recording = sd.rec(
    int(duration * MIC_RATE),
    samplerate=MIC_RATE,
    channels=1,
    dtype='int16',
    device=MIC_DEVICE
)
sd.wait()

# Stats
audio = recording.flatten()
peak = np.abs(audio).max()
mean = np.abs(audio).mean()

print(f"\n--- Results ---")
print(f"Peak amplitude: {peak} (out of 32767)")
print(f"Mean amplitude: {mean:.1f}")
print(f"Normalized peak: {peak/32767:.3f}")

if peak < 100:
    print("⚠️  Mic is essentially silent - might be muted or disconnected")
elif peak < 1000:
    print("⚠️  Mic level is very low")
else:
    print("✅ Mic is capturing audio normally")