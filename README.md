# Pi Assistant

A local, offline voice assistant running on Raspberry Pi 5. Detects a custom wake word, transcribes speech, and (eventually) responds with a local LLM and text-to-speech — all without sending data to the cloud.

## Features

- ✅ Custom wake word detection ("Hey Awesome-o") using OpenWakeWord
- ✅ Voice-activated recording with adaptive silence detection
- ✅ Local speech-to-text using whisper.cpp (compiled from source for ARM64)
- ⏳ Local LLM responses via Ollama (in progress)
- ⏳ Text-to-speech output via Piper (planned)

## Hardware

- Raspberry Pi 5 (4GB+ recommended)
- USB microphone
- USB speaker

## Stack

- **Wake word**: [OpenWakeWord](https://github.com/dscripka/openWakeWord) with custom-trained model
- **Speech-to-text**: [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (ggml-base.en model)
- **LLM**: [Ollama](https://ollama.com) running `gemma3:1b`
- **TTS**: [Piper](https://github.com/rhasspy/piper) (planned)

## Project Structure
pi-assistant/
├── pi_assistant.py        # Main assistant pipeline
├── test_wakeword.py       # Wake word detection test
├── tests/
│   └── test_transcribe.py # Whisper transcription test
├── wakeword.onnx          # Custom-trained wake word model
└── README.md


## Status

This is a learning project — built piece by piece to understand how local AI voice assistants work end-to-end.

## Inspiration

Heavily inspired by [be-more-agent](https://github.com/brenpoly/be-more-agent) by brenpoly. This is a stripped-down version focused on the core voice loop without the GUI / camera / animations.

## What I learned

## License

MIT