# Contributing to `bitplane-paged-attn`

## Local Setup

```bash
# Core + CPU tests & linter
pip install -e ".[dev]"

# Full GPU + Hugging Face + benchmark plotting stack
pip install -e ".[all]"
```

## Verification

```bash
ruff check src tests
pytest tests/test_bitplane_math.py -v   # CPU-safe math & bit-plane identities
pytest tests -v                         # Full GPU / Triton / HF Cache suite (CUDA required)
```

## Architecture Note

Triton GPU kernels are organized by family under `src/bitplane_attn/kernels/` (`_common.py`, `stage1_stage2.py`, `gated.py`, `dualstream.py`, `paged_dualstream.py`) and re-exported via `src/bitplane_attn/triton_kernels.py` for backwards compatibility. Keep top-level `bitplane_attn` imports lazy for optional `triton` and `transformers` dependencies so CPU-only environments remain importable.
