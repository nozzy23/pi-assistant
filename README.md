# Pi Assistant

A fully offline voice assistant running on a Raspberry Pi 5. Say the wake word and get spoken answers back all on your device.
Built from scratch as a learning project to understand every layer of a modern voice AI system: Those layers are:
Wake word detection
Speech-to-text
LLM inference
and text-to-speech

![Language](https://img.shields.io/badge/Python-3.13-blue)
![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Working-brightgreen)

## Demo

The full conversational loop runs entirely on the Pi:

[LISTENING] say the wake word...
[WAKE] Detected! (wakeword: 0.812, hits: 3)
[RECORDING] Speak now...
[RECORDING] Silence detected, stopping.
[RECORDING] Captured 3.5 seconds
[TRANSCRIBE] Heard: "What is the capital of Spain?"
[LLM] Thinking...
[LLM] Reply: "Madrid is the capital of Spain. It's a really interesting city!"
[SPEAK] Generating audio...
[SPEAK] Playing...
[DONE] Back to listening...

### Sample Interactions

**Q: "What is the capital of France?"**
> The capital of France is Paris.

**Q: "How do I say hello in French?"**
> Bonjour! It means "hello" in French. You can also say "Salut!" which means "Hi!"

**Q: "Who won the 2022 World Cup?"**
> Argentina won! They defeated France in the final.

_Note: The LLM (gemma3:1b) has a training cutoff in early 2024, so questions about very recent events may not be answered accurately._


## Features

- ✅ **Custom wake word** — trained specifically for "Hey Awesome-o" using OpenWakeWord
- ✅ **Sustained-frame detection** — requires 3 consecutive high-confidence frames to reduce false positives
- ✅ **Adaptive voice recording** — automatically stops when 1.5s of silence is detected
- ✅ **Local speech-to-text** — whisper.cpp compiled from source with ARM64 optimizations
- ✅ **Whisper artifact filtering** — regex-based cleanup of non-speech tags like `[BLANK_AUDIO]` and `(sighs)`
- ✅ **Local LLM responses** — Ollama running gemma3:1b for conversational replies
- ✅ **Text-to-speech output** — Piper TTS 
- ✅ **Auto-detected audio devices** — resolves USB mic/speaker by name so index shuffling doesn't break the app
- ✅ **100% offline after setup** — no cloud APIs

## Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| **Wake word** | [OpenWakeWord](https://github.com/dscripka/openWakeWord) | Custom-trained model with 20,000 synthetic examples |
| **Speech-to-text** | [whisper.cpp](https://github.com/ggerganov/whisper.cpp) | Compiled from source with `ggml-base.en` model |
| **LLM** | [Ollama](https://ollama.com) + `gemma3:1b` | 1B parameter model chosen for Pi memory constraints |
| **Text-to-speech** | [Piper](https://github.com/rhasspy/piper) | Pre-compiled binary, `en_GB-semaine-medium` voice |
| **Audio I/O** | [sounddevice](https://python-sounddevice.readthedocs.io/) | Real-time mic capture and speaker output |
| **Language** | Python 3.13 | Wraps native binaries via `subprocess` |

## Project Structure

```
pi-assistant/
├── pi_assistant.py            # Main assistant pipeline (~250 lines)
├── test_wakeword.py           # Standalone wake word test
├── tests/
│   ├── test_transcribe.py     # Verifies Whisper transcription
│   └── test_mic.py            # Diagnostic mic input test
├── wakeword.onnx              # Custom-trained wake word model
├── piper/                     # Piper TTS binary + voice model (gitignored)
├── whisper.cpp/               # Cloned + compiled Whisper (gitignored)
├── .gitignore
├── README.md
└── venv/                      # Python virtual environment (gitignored)
```

## Setup

Full setup takes about **1-2 hours** on a Raspberry Pi 5. Broken into six phases you can pause between.

### Prerequisites

- **Raspberry Pi 5** (4GB+ RAM recommended, 8GB ideal)
- **Raspberry Pi OS** (64-bit, Trixie or Bookworm)
- **USB microphone** and **USB speaker** (built-in mic/speaker combo works too)
- **Google account** for training the wake word in Colab
- **~2 GB of free storage** for models and binaries

---

### Phase 1: System Setup (~10 min)

Update your Pi and install audio development libraries:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-dev libasound2-dev portaudio19-dev git
```

Clone this repo:

```bash
cd ~
git clone https://github.com/nozzy23/pi-assistant.git
cd pi-assistant
```

Create a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install sounddevice numpy openwakeword ollama
```

**Verify**: `python3 -c "import sounddevice, numpy, openwakeword, ollama; print('All imports OK')"`

---

### Phase 2: Install Ollama (~10 min)

Ollama is the runtime that runs local LLMs:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

Pull the language model (~800 MB download):

```bash
ollama pull gemma3:1b
```

**Verify**: `ollama run gemma3:1b "Say hello in 5 words"` should return a response.

---

### Phase 3: Train Your Wake Word (~1 hr)

The included `wakeword.onnx` recognizes "Hey Awesome-o." To train your own wake word:

1. Open the [OpenWakeWord Colab notebook](https://colab.research.google.com/drive)
2. `File → Save a copy in Drive`
3. `Runtime → Change runtime type → T4 GPU`
4. Cell 1: enter your wake word phrase (spell phonetically if needed, e.g., `hay_AW_sum_oh`)
5. Cell 2: run the negative-data download (~15 min)
6. Cell 3: set `number_of_examples = 20000`, then run training (~40 min)
7. Download the resulting `.onnx` file
8. Copy it to your Pi:
```bash
   scp your-wakeword.onnx pi@<PI_IP>:~/pi-assistant/wakeword.onnx
```

---

### Phase 4: Compile whisper.cpp (~15 min)

Install build tools:

```bash
sudo apt install -y build-essential cmake
```

Clone and compile:

```bash
cd ~/pi-assistant
git clone https://github.com/ggerganov/whisper.cpp.git
cd whisper.cpp
cmake -B build
cmake --build build -j --config Release
```

Download the model (~150 MB):

```bash
sh ./models/download-ggml-model.sh base.en
cd ..
```

**Verify**: `./whisper.cpp/build/bin/whisper-cli --help` should print usage info.

---

### Phase 5: Install Piper TTS (~5 min)

Download the pre-compiled binary:

```bash
cd ~/pi-assistant
mkdir -p piper
wget -O piper.tar.gz https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_aarch64.tar.gz
tar -xvf piper.tar.gz -C piper --strip-components=1
rm piper.tar.gz
```

Download the voice model (~74 MB):

```bash
cd piper
wget -nc -O en_GB-semaine-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/semaine/medium/en_GB-semaine-medium.onnx
wget -nc -O en_GB-semaine-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/semaine/medium/en_GB-semaine-medium.onnx.json
cd ..
```

**Verify**: 
```bash
echo "Hello, this is a test." | ./piper/piper --model ./piper/en_GB-semaine-medium.onnx --output_file test.wav
```
A `test.wav` file should be created.

---

### Phase 6: Configure Audio Devices

Plug in your USB mic and speaker, then find their names:

```bash
python3 -c "import sounddevice as sd; print(sd.query_devices())"
```

Look at the output and identify unique keywords in your mic and speaker names. Then update `pi_assistant.py`:

```python
MIC_DEVICE = find_device_by_name("PnP", kind="input")        # change "PnP" to a keyword from your mic name
SPEAKER_DEVICE = find_device_by_name("Composite", kind="output")  # change "Composite" to a keyword from your speaker name
```

**Verify** by running the assistant:

```bash
python3 pi_assistant.py
```

You should see:

```
[AUDIO] mic at index X, Speaker at index Y
[INIT] Loading wake word model...
[INIT] Ready!
[LISTENING] say the wake word...
```

Say your wake word — you should hear a beep and be able to have a full conversation.

---

### Running The Assistant

Once set up, launching is a two-line ritual:

```bash
cd ~/pi-assistant && source venv/bin/activate
python3 pi_assistant.py
```

Say your wake word, ask a question, and enjoy your fully offline AI assistant.

Press `Ctrl+C` to exit.

## What I Learned

Building this end-to-end taught me far more than any single tutorial could. The interesting parts weren't the individual libraries — they were the interfaces between them.

### Systems Thinking & Audio Pipelines

- Sample rates are the invisible glue of any audio system. My USB mic captured at 48 kHz, OpenWakeWord required 16 kHz, Piper output 22.05 kHz, and my speaker demanded 48 kHz — every boundary needed resampling.
- Nearest-neighbor resampling is fast enough for real-time work on a Pi even though it's not the highest quality technique. Perfect is the enemy of shipping.
- USB device indices are not stable across reboots on Linux. I refactored from hardcoded indices to name-based lookups (`find_device_by_name()`) so shuffled USB devices don't break the app.

### Compiling from Source

- Cross-compiling C++ projects for ARM64 — cmake detected my exact CPU (Cortex-A76) and enabled every optimization my chip supports (NEON, FMA, dotprod, FP16) while gracefully skipping features it doesn't have (i8mm, SVE, SME).
- The difference between `Debug` and `Release` builds, and why `Release` matters for real workloads.
- OpenMP for parallel computing — the same 4 cores can transcribe ~6x faster than real-time by splitting work across threads.

### Working with Local LLMs

- Every LLM has a training cutoff — my gemma3:1b confidently didn't know who won the 2026 World Cup, and that's a fundamental limitation, not a bug.
- System prompts drastically shape output style. Without one, the LLM would return long, formatted responses that would sound terrible when spoken aloud.


### Neural Networks in Practice

- I trained a custom wake word model in Google Colab using 20,000 synthetic examples generated by a TTS model — no hand-recorded audio required.
- Wake word models are stateful — they maintain internal audio buffers between calls. Calling `.predict()` three times in a row (a bug I introduced through copy-paste) corrupted the buffer with duplicate audio and destroyed detection. Fresh eyes on my own code caught this after hours of debugging.
- Sustained detection (requiring N consecutive high-confidence frames) plus leaky integration (soft-decrementing instead of hard-resetting on misses) dramatically improved reliability against false positives.

### Software Engineering Practices

- Testing isn't optional — even a simple `tests/test_transcribe.py` caught a typo-based bug that would have wasted debugging time.
- Atomic commits (one logical change per commit) make git history readable and rollback-friendly.
- SSH key-based authentication is far superior to password-based access for repeated Git operations.
- Absolute paths are more robust than relative paths for module-level configuration — they eliminate an entire class of "works in one directory, breaks in another" bugs.

### The Meta-Lesson

The biggest realization: **modern AI isn't magic, it's plumbing.** ChatGPT, Siri, Alexa — they're all pipelines like this one, just with bigger models and more polish. Understanding this whole stack demystifies the entire field.

## Credits & Inspiration

This project would not exist without the work of many open-source authors:

- **[be-more-agent](https://github.com/brenpoly/be-more-agent)** by [brenpoly](https://github.com/brenpoly) — the original inspiration and reference implementation. This project is a stripped-down version focused on the core voice loop, without the GUI, camera, or face animations of the original.
- **[whisper.cpp](https://github.com/ggerganov/whisper.cpp)** and **[ggml](https://github.com/ggerganov/ggml)** by [Georgi Gerganov](https://github.com/ggerganov) — the C++ port of OpenAI's Whisper that makes local speech-to-text on a Pi actually viable. Also the foundation of the entire local-AI ecosystem.
- **[OpenWakeWord](https://github.com/dscripka/openWakeWord)** by [David Scripka](https://github.com/dscripka) — the wake word engine and the Colab notebooks that let non-ML-engineers train custom models.
- **[Piper](https://github.com/rhasspy/piper)** by the [Rhasspy](https://github.com/rhasspy) project — fast, high-quality neural TTS that runs comfortably on ARM.
- **[Ollama](https://ollama.com)** — the LLM runtime that makes running local models as simple as `ollama run`.
- **[Google Gemma](https://ai.google.dev/gemma)** — the compact LLM used for conversation, small enough to fit a Pi's memory.

## License

MIT — see [LICENSE](LICENSE) for details.

## Contact

Built by **Oscar Nunez** as a learning project.
- GitHub: [@nozzy23](https://github.com/nozzy23)
