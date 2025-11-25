# Setup

```bash
# Use Python 3.10 (oldest supported per pyproject.toml)
uv venv --python 3.10
source .venv/bin/activate

# Standard install (allows building from source - needed for omegaconf/antlr4)
uv pip install -e ".[all]"

# Fix transformers compatibility (see issue below)
uv pip install "transformers<4.45"

# Run checks
make run-checks
```

# Dependency Issues

## 1. OmegaConf version (RESOLVED by not using --only-binary)

The `--only-binary :all:` flag causes uv to install old omegaconf (<2.1.0) because
newer versions require building `antlr4-python3-runtime` from source.

Old omegaconf uses `register_resolver()` but the code needs `register_new_resolver()`
(added in 2.1.0). This causes ~9 test failures.

**Fix:** Don't use `--only-binary :all:`. Let uv build from source.

## 2. Transformers DynamicCache incompatibility (needs code fix)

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
