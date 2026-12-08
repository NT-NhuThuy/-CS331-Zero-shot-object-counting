# Local validation report

- Input archive ZIP CRC passed; original SHA256SUMS all passed (77 original members). No source hashes were substituted.
- Python syntax/compile check passed for all released modules and scripts.
- CLI help passed.
- 11 CPU unit tests passed (including mocked evidence generation).
- 2,000 deterministic synthetic cases: F3 representative records, trace, count, original selection and bounded pool exactly matched the supplied original implementation.
- Actual final worker subprocess passed with synthetic upstream receipts; no ablation output.
- AST equality passed for nine active functions/classes (selection, rotation decision, unary dual, canonical/bounded pool, LM, load_vq, region encoding, pair decoding).

No real GPU/weights were available in this authoring environment. No fresh full CLI neural test, upstream clean-install test, MUCCA replay, or benchmark recomputation was performed. Tests are software-level only. The original uploaded archive lacks the complete restored CountGD++ checkout, SAM2 YAML configs, full upstream license texts, and model assets. Confirm rights and run asset preflight and neural parity before publishing as reproducible.
