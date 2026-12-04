# SpeechForge

A speech server you run on your own GPU machine: speech-to-text and text-to-speech behind one connection, built for realtime voice chat.

[![License: MIT-0](https://img.shields.io/badge/license-MIT--0-blue.svg)](LICENSE)

## Why SpeechForge

- Your voice chat stays on your hardware. Nothing is sent to a hosted speech service and the server stores no audio or text.
- Talk and listen over one WebSocket per conversation, so a reply can start speaking while the text is still arriving.
- Share a GPU with a language model server. SpeechForge asks [StudioForge](https://github.com/LaserLloyd/StudioForge) for a lease on one card, never pushes the chat model off it, and leaves when a higher-priority job asks.
- Voices are cloned from a short reference, so a client that also runs the same TTS model on its CPU keeps one timbre on both sides.

## Features

**Streaming speech-to-text.** NVIDIA Parakeet TDT 0.6B v2 sends a partial result every 160 ms and a final result with word timings when you flush.

**Turn detection.** Smart Turn v3.2 scores whether the speaker has finished. It is only asked after a silence floor that the client can raise but not lower, and it gives a score, not a decision.

**Streaming text-to-speech with cloned voices.** Chatterbox-Turbo (Resemble AI) streams 40 ms audio frames, can be cancelled in under 10 ms, and speaks with a stored voice.

**Additionally:**

- OpenAI-style one-shot routes for transcription and speech ([API](docs/API.md))
- Bearer-token auth on every route but `/health`; a browser `Origin` is refused ([security review](docs/SECURITY-REVIEW.md))
- Blue/green updates with a self-test and automatic rollback ([install](docs/INSTALL.md))
- System-tray controller for Windows
- Optional extra engines: Qwen3-TTS, dots.tts, Nemotron streaming STT, Fish Audio Drama 3 ([engines](docs/ENGINES.md))
- Measured latency on an RTX 3090 ([benchmarks](docs/BENCHMARKS.md))

Status: 0.4.0, alpha, in daily use as the speech server for [DisPatch Voice](https://github.com/LaserLloyd/DisPatch_Voice). Design log: [DECISIONS.md](DECISIONS.md).

## Quick start

On the Windows GPU machine, in an elevated PowerShell, with `install.ps1` from this repository in the current folder:

```
powershell -ExecutionPolicy Bypass -File install.ps1 -BoxAddress <address of the machine that will connect>
& "C:\SpeechForge\current\launchers\SpeechForge Tray.bat"
```

The installer fetches the newest release, downloads and hash-checks the models (about 6 GB), opens a firewall rule for that one address and **prints a bearer token once**. Copy it to your client. Then check from the client machine:

```
curl http://<gpu machine address>:1236/health
```

You should see `{"ok":true,...}`, and an "SF" icon with a status dot in the tray. Other install paths (a fork, an offline bundle, a plain checkout): [docs/INSTALL.md](docs/INSTALL.md).

## Requirements

- Windows 11 and an NVIDIA driver R580 or newer; about 7 GB of VRAM on the card it uses (fp16 Chatterbox)
- Python 3.12 through uv, which the installer sets up; no CUDA toolkit needed
- Works with [DisPatch Voice](https://github.com/LaserLloyd/DisPatch_Voice) as a client and [StudioForge](https://github.com/LaserLloyd/StudioForge) for GPU sharing (optional)

## Documentation

| Topic | Document |
| --- | --- |
| Install, commands, exposure | [docs/INSTALL.md](docs/INSTALL.md) |
| Everyday operation, updates, troubleshooting | [docs/RUNBOOK.md](docs/RUNBOOK.md) |
| How a client uses it, measured numbers | [docs/CLIENT-GUIDE.md](docs/CLIENT-GUIDE.md) |
| WebSocket protocol | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| HTTP routes | [docs/API.md](docs/API.md) |
| Engines and listening test | [docs/ENGINES.md](docs/ENGINES.md), [docs/LISTENING-TEST.md](docs/LISTENING-TEST.md) |
| Security review | [docs/SECURITY-REVIEW.md](docs/SECURITY-REVIEW.md) |
| Benchmarks | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| Development, design log | [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), [DECISIONS.md](DECISIONS.md), [docs/SPEC.md](docs/SPEC.md) |
| Model licences | [docs/LICENCES.md](docs/LICENCES.md) |

## How it compares

As of December 2026, from each project's own README and documentation.

| | SpeechForge | [Speaches](https://github.com/speaches-ai/speaches) | [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) | [LocalAI](https://github.com/mudler/LocalAI) |
| --- | --- | --- | --- | --- |
| Speech-to-text | Yes (Parakeet) | Yes (faster-whisper) | No | Yes |
| Text-to-speech | Yes (Chatterbox) | Yes (Piper, Kokoro) | Yes (Kokoro) | Yes |
| OpenAI-compatible routes | Yes, one-shot routes | Yes | Yes | Yes |
| Realtime session over one WebSocket (STT, turn detection, TTS) | Yes | Has a realtime API | TTS only | Supports the OpenAI Realtime API over WebSocket |
| Voice cloning | Yes | Not stated | No | Yes, in some of its speech backends |
| CPU-only | No, NVIDIA GPU required | Yes | Yes | Yes |
| Docker | No, Windows installer | Yes | Yes | Yes |
| Licence | MIT-0 | MIT | Apache 2.0 | MIT |

Speaches is the better pick if you want a drop-in OpenAI-style server that runs in Docker, on CPU or GPU, with many Whisper models. Kokoro-FastAPI is the better pick if you only need text-to-speech and want a small container. LocalAI is the better pick if you want one server for chat models, images and speech together, on several makes of GPU or on CPU alone. SpeechForge is for a Windows GPU machine that serves a live voice conversation and shares the card with a language model.

OpenAI's Realtime API offers this as a web API: a speech-to-speech session over WebRTC or WebSocket, with turn detection on by default and a list of preset voices ([its documentation](https://platform.openai.com/docs/guides/realtime)). It is the better pick when you want a live voice session from OpenAI's API and have no GPU to run one on. SpeechForge runs on your own machine and clones voices from a short reference.

ElevenLabs offers text-to-speech, speech-to-text and voice cloning through its API, and ElevenAgents for spoken conversations with turn-taking ([its documentation](https://elevenlabs.io/docs/overview)). It is the better pick when you want its voices, or have no GPU to run speech on.

## License and contact

MIT-0 ([LICENSE](LICENSE)); model licences in [docs/LICENCES.md](docs/LICENCES.md). Issues and discussion: the GitHub issue tracker. More projects: [laserlloyd.com/ai](https://www.laserlloyd.com/ai/).
