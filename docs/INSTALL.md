# Install and operate (Windows host)

One elevated run of [`install.ps1`](../install.ps1) installs the newest `v*` release tag straight
from this repository (`-Source <git URL | bundle | clone path>` for a fork or an offline bundle;
`-Tag` to pin one): driver/OS checks, uv, `releases\<tag>` + `current` layout, locked
environment, hash-verified models, token shown once, firewall rule scoped to the box
(`-BoxAddress`; the whole tailnet range when omitted), mini dumps, an at-logon **tray** (an "SF"
icon with a status dot; DECISIONS S25), `doctor`. It serves on CUDA device 0 with no card-name
check unless `-Device` / `-ExpectName` say otherwise (`gpu.devices`, `gpu.expect_name`).
Re-running it is safe. Updates are blue/green from the same source with a canary self-test and
automatic rollback. A plain checkout with `SPEECHFORGE_DATA_DIR` set works too (the developer
layout). Details: [`docs/RUNBOOK.md`](RUNBOOK.md).

| Command | What |
| --- | --- |
| `speechforge serve` / `supervise` | the server / the restart loop the launcher runs |
| `speechforge tray` | system-tray controller (`tray` extra): adopts a running server or launches `supervise`; status dot, restart, stop, logs, start at logon |
| `speechforge doctor [--full]` | driver R580+, CUDA, ORT window, cards (sm), models.lock, bind, token, firewall |
| `speechforge fetch-models` / `verify-models` | download / re-check every file against `models.lock` |
| `speechforge token new\|rotate\|fingerprint` | 256-bit bearer token; rotation keeps the old one 5 minutes |
| `speechforge bench --url ws://host:1236/v1/realtime` | the phase-1 acceptance gates, PASS/FAIL |
| `speechforge update --check\|--apply\|--rollback [--source URL\|PATH] [--tag T]` | blue/green release switch from a git remote or a bundle |

Requirements: Windows 11, NVIDIA driver R580+, Python 3.12 via uv,
`onnxruntime-gpu[cuda,cudnn] >=1.28,<1.32` (CUDA 13 + cuDNN 9 as pip wheels; no CUDA toolkit).
~7 GB of VRAM on the leased card, measured with fp16 Chatterbox (`models.tts_dtype: fp16`; the
shipped default is fp32).

Exposure: the server binds loopback and the host's tailnet address only (never `0.0.0.0`),
every route but `/health` needs the bearer token in an `Authorization` header, a browser
`Origin` is refused, and the token is never logged. The security review of the tree is
[`docs/SECURITY-REVIEW.md`](SECURITY-REVIEW.md).

Engines beyond the default pair (Qwen3-TTS, dots.tts, Nemotron streaming STT, and Fish Audio
Drama 3 as an add-on built by `speechforge engine-setup drama3`) and what each measured:
[`docs/ENGINES.md`](ENGINES.md). A blind listening test for choosing between
voices: [`docs/LISTENING-TEST.md`](LISTENING-TEST.md).
