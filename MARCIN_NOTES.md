# Setup

```bash
# Use Python 3.10 (oldest supported per pyproject.toml)
uv venv --python 3.10
source .venv/bin/activate

# Standard install (allows building from source - needed for omegaconf/antlr4)
uv pip install -e ".[all]"

# Fix transformers compatibility (see issue below)
uv pip install "transformers<4.45"

# Install accelerate (needed for device_map="auto" in HF tests)
uv pip install accelerate

# Run checks
make run-checks
```

## Installing flash-attn (optional, for GPU acceleration)

flash-attn is not in dependencies because it requires exact PyTorch + CUDA + Python version match.
Wheels are hosted on GitHub releases, not PyPI.

**Process:**
1. Check your environment:
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, CXX11 ABI: {torch._C._GLIBCXX_USE_CXX11_ABI}')"
   ```

2. Find matching wheel at https://github.com/Dao-AILab/flash-attention/releases

3. If no wheel matches your PyTorch version, downgrade PyTorch:
   ```bash
   uv pip install torch==2.8.*  # or version matching available wheel
   ```

4. Install wheel directly:
   ```bash
   uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
   ```

# Test Status Overview

| Area | Status | Notes |
|------|--------|-------|
| CPU tests | ⚠️ Partial | DynamicCache issue in hf_olmo (pin transformers<4.45) |
| GPU core tests | ✅ Pass | `tests/model_test.py` works |
| GPU hf_olmo tests | ❌ Fail | Device mismatch bug in HF wrapper |
| flash-attn tests | ⚠️ Skip if missing | `fused_loss`, `test_flash_attention_2` need flash-attn |

**Run GPU tests excluding known issues:**
```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
pytest -v -m gpu tests/ -k "not (flash or fused_loss)" --ignore=tests/hf_olmo
```

# Dependency Issues

## OmegaConf version (RESOLVED by not using --only-binary)

The `--only-binary :all:` flag causes uv to install old omegaconf (<2.1.0) because
newer versions require building `antlr4-python3-runtime` from source.

Old omegaconf uses `register_resolver()` but the code needs `register_new_resolver()`
(added in 2.1.0). This causes ~9 test failures.

**Fix:** Don't use `--only-binary :all:`. Let uv build from source.

## Transformers DynamicCache incompatibility (needs code fix)

**Issue:** `transformers>=4.45` changed KV cache API from `List[Tuple[Tensor, Tensor]]`
to `DynamicCache` objects. OLMo's HF integration (`hf_olmo/modeling_olmo.py`) expects
the old format:

```python
# olmo/model.py:1308 - expects old tuple format
past_length = past_key_values[0][0].size(-2)

# But transformers now passes DynamicCache where [0][0] returns None
# Causes: AttributeError: 'NoneType' object has no attribute 'size'
```

**Temporary fix:** Pin older transformers:
```bash
uv pip install "transformers<4.45"
```

**Proper fix needed:** Update `hf_olmo/modeling_olmo.py` to handle `DynamicCache` API.
This only affects HF pipeline integration (`test_pipeline`), not core training.

## CUDA deterministic mode requires cuBLAS config

Tests use `torch.use_deterministic_algorithms(True)` for reproducibility. With CUDA, this
requires setting an environment variable:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
pytest -v tests/
```

Without this, you get: `RuntimeError: Deterministic behavior was enabled... but this operation is not deterministic because it uses CuBLAS`
