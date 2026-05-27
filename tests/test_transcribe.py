"""
Test file for transcribe() function in pi_assistant.py

Run with: python3 tests/test_transcribe.py
(Run from the pi-assistant root folder, NOT from inside tests/)
"""

import sys
import os

# Add the parent folder to Python's path so we can import pi_assistant
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pi_assistant import transcribe

def test_transcribe_existing_recording():
    """Verify transcribe() works on the existing recording.wav file."""
    print("\n" + "=" * 50)
    print("TEST: transcribe_existing_recording")
    print("=" * 50)
    
    result = transcribe("recording.wav")
    ...


def test_transcribe_existing_recording():
    """Verify transcribe() works on the existing recording.wav file."""
    print("\n" + "=" * 50)
    print("TEST: transcribe_existing_recording")
    print("=" * 50)
    
    result = transcribe("recording.wav")
    
    # Basic checks
    assert result is not None, "Result should not be None"
    assert isinstance(result, str), "Result should be a string"
    assert len(result) > 0, "Result should not be empty"
    
    print(f"✅ PASSED: Got transcription ({len(result)} chars)")
    print(f"   Text: \"{result}\"")
    return True


if __name__ == "__main__":
    print("Running transcribe tests...")
    
    try:
        test_transcribe_existing_recording()
        print("\n" + "=" * 50)
        print("✅ All tests passed!")
        print("=" * 50)
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 ERROR: {e}")
        sys.exit(1)