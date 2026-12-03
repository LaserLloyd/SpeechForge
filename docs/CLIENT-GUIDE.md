# How a client uses SpeechForge

## Overview

text-to-speech with cloned voices** (Resemble AI's Chatterbox-Turbo), all on ONNX Runtime's CUDA
execution provider, over one persistent WebSocket per conversation (`sf.1`).

It runs on a multi-GPU Windows box that also runs [StudioForge](https://github.com/LaserLloyd/StudioForge)
(the LLM server) without fighting it: it takes a StudioForge **GPU lease** on one card while a
voice chat is open, never displaces the chat model, leaves when a better-class tenant asks, and
gives the card back after a quiet spell. A server that loaded without a lease (StudioForge
away) keeps asking for one and gives way the moment it is refused. It is a separate program on
purpose (DECISIONS S1).

**Status:** 0.4.0, alpha, in daily use. It has served the
[DisPatch](https://github.com/LaserLloyd/DisPatch_Chat) voice chat
([DisPatch Voice](https://github.com/LaserLloyd/DisPatch_Voice) 1.1.0 and later) from an RTX
3090 since 2026-10-11. Unit-tested with CPU fakes (protocol, sessions, leases, residency,
limits, auth, engines behind fakes: 395 tests), end to end with the real models on the CPU
provider, and benchmarked on the card ([`BENCHMARKS.md`](BENCHMARKS.md)).

**Read more:** [laserlloyd.com/ai](https://www.laserlloyd.com/ai/) for the rest of the local-AI
projects, including the [StudioForge write-up](https://www.laserlloyd.com/projects/studioforge-gpu-only-llm-server/)
and the [DisPatch write-up](https://www.laserlloyd.com/projects/dispatch-self-hosted-ai-chat/).

## Measured numbers

Measured on the host (fp16 Chatterbox, one session, over a WireGuard tailnet):

| What | Value |
| --- | --- |
| first TTS audio after the text arrives | p50 ~200 ms, p90 200-500 ms run to run |
| TTS real-time factor | 0.24-0.26 |
| `stt.flush` to `stt.final`, 8-15 s utterances under continuous partials | p50 90 ms, p99 170 ms |
| end of turn after the last word (700 ms floor + Smart Turn) | p50 ~0.8 s |
| `cancel` to GPU idle | < 10 ms |
| round-trip word error rate (TTS then STT) | 2.5 % |
| cold load of both models | 18-25 s (warm on boot is a config switch) |

The first client is the DisPatch voice add-on. The rule both sides keep: **the box decides,
the rig computes**, and **voice never waits on the rig** -- the client runs its own CPU engines
until `ready`, and falls back within a second if pongs stop.

```
box -> rig   hello{proto:"sf.1"}                       rig -> box  ready{engines, gpu, limits, lease}
box -> rig   20 ms mic frames (16 kHz PCM16)           rig -> box  stt.vad, stt.partial (160 ms), eou{p}
box -> rig   stt.flush{id}                             rig -> box  stt.final{text, words, upto}
box -> rig   tts.open{ctx, gen, voice}, tts.text ...   rig -> box  tts.started, tts.words, 40 ms audio frames, tts.done
box -> rig   cancel{gen} / credit / tts.pause          rig -> box  cancelled{stop_ms}
box -> rig   ping every 250 ms                         rig -> box  pong{gpu_util, vram_free_mib}
```

What the server promises a client, and what it never does:

* `eou{p}` is a score, not a decision. It fires once per pause, after at least
  `eou.min_silence_ms` (700 ms; 1000 ms when the running partial does not end a sentence);
  the client's `stt.config` can only raise that floor.
* A `played_ms` credit report is held until the next report; a client re-sends it every 250 ms
  while a reply is open. `limits.max_text` (2000 characters) is per context, one active and one
  queued context per session, and a longer reply continues in a fresh context.
* Lease states a client will see in `ready` and `state`: `held`, `unleased` (serviceable),
  `vacating{deadline_s}` (finish the reply, open no new one), `lost`. A vacate waits only for
  audio in progress, never for an idle open context.
* Voices are cloned from the four Chatterbox conditioning tensors (`PUT /v1/voices/<sha256>`),
  so a client that also runs Chatterbox on its CPU keeps one timbre on both. Reference clips are
  accepted only when `voices.allow_reference_clip` is on, and are cleaned before the encoder
  sees them.
* It never ends a turn, never calls an LLM and never stores audio or text.

Protocol: [`PROTOCOL.md`](PROTOCOL.md). HTTP utilities (health, ready, metrics,
voice storage, OpenAI-compatible one-shot routes): [`API.md`](API.md). Client-side
behaviour (deadlines, failover, when a turn starts on the rig):
[DisPatch Voice's rig guide](https://github.com/LaserLloyd/DisPatch_Voice/blob/main/docs/voice-chat/rig.md).
Reference client code: `src/speechforge/client.py` (`RigClient`), `bench.py` (a complete
session: voice upload, speak, cancel timing, mic streaming, a two-session soak).
