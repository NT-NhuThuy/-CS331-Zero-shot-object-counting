# Demo test report

Packaging environment: Linux CPU, Python 3.13, Gradio 6.5.1. No GPU model weights used.

- 22 unit tests passed (`python -B -m unittest discover -s tests -v`), including inherited graph/solver tests, synthetic example count stages, theoretical identity calls, replay hash mismatch, evidence coverage and count mismatch rejection.
- Gradio Blocks constructed successfully (50 components). Started local HTTP server on 127.0.0.1:7867; `gradio_client` successfully called `/illustrate` with JIER (3→2→4→3 counts, 9→6 theoretical identity calls) and FQIE absent case (count 0). Server closed after test.
- Python source compile check passed. All inherited `fqie/*.py` modules except the two explicitly documented orchestration/UTF-8 changes remain byte-identical to the JIER candidate archive.
- Windows-specific clean installation, real GPU inference and original benchmark neural parity were NOT tested. The HTTP illustration validates UI and solver, not detector or VLM performance.
