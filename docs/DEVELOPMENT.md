# Development

```
uv sync --extra dev
uv run pytest -q                       # CPU fakes only: no ONNX Runtime, no models
uv run ruff check .
SPEECHFORGE_TEST_MODELS=<dir> uv run --extra cpu pytest tests/test_real_models.py
sh scripts/install-hooks.sh            # scrub hooks: no private data in commits
python scripts/scrub_check.py          # the same scan by hand (CI runs it on every push)
```

Models sit behind small adapters (`engines/base.py`, `engines/turn.py`); transport
(`realtime.py`, `session.py`, `tts_ctx.py`, `stt_stream.py`), residency/leases (`residency.py`,
`lease.py`) and the engines are separate layers. Design log: [`DECISIONS.md`](../DECISIONS.md);
the specification the first build was written to: [`docs/SPEC.md`](SPEC.md).

No private data ships: hostnames, addresses, tokens, voices, reference clips and listening-test
renders are all git-ignored or scanned for (`scripts/scrub_check.py` fails the commit, the
push and the CI run). A fork adds its own identifiers to the git-ignored
`scripts/scrub-rules.local.txt`.
