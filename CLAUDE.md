# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OLMo (Open Language Model) is a repository for training and using AI2's state-of-the-art open language models. It includes full training pipelines, model implementations, evaluation tools, and checkpoint management for models ranging from 1B to 32B parameters.

## Development Commands

### Installation
```bash
# Install from source (recommended for training/fine-tuning)
pip install -e .[all]

# Or install just dev dependencies
pip install -e .[dev]

# Or install just training dependencies
pip install -e .[train]
```

### Code Quality Checks
```bash
# Run all checks (format, lint, type-check, test)
make run-checks

# Individual checks
isort --check .          # Check import sorting
black --check .          # Check code formatting
ruff check .             # Lint code
mypy .                   # Type checking
pytest -v tests/         # Run tests

# Auto-format code
isort .
black .
```

### Testing
```bash
# Run all tests
pytest -v --color=yes tests/

# Run specific test module
pytest -v tests/model_test.py

# Run with coverage
pytest -v --cov olmo.model tests/model_test.py

# Run GPU tests (requires CUDA)
pytest -v -m gpu tests/

# Run without GPU
CUDA_VISIBLE_DEVICES='' pytest -v tests/
```

### Training

#### Basic Training
```bash
# Multi-GPU training (recommended)
torchrun --nproc_per_node=8 scripts/train.py configs/path/to/config.yaml

# Single GPU or CPU
python scripts/train.py configs/path/to/config.yaml

# Override config settings
torchrun --nproc_per_node=8 scripts/train.py configs/path/to/config.yaml \
  --run_name=my_experiment \
  --save_folder=/path/to/checkpoints \
  --model.learning_rate=3.0e-4
```

#### Training on Mac Silicon
```bash
python scripts/train.py configs/tiny/OLMo-20M.yaml --save_overwrite
```
Note: Requires PyTorch 2.5.x or higher

### Checkpoint Management

#### Convert Checkpoints
```bash
# OLMo to Hugging Face Transformers (OLMo 2)
python scripts/convert_olmo2_to_hf.py \
  --input_dir /path/to/olmo/checkpoint \
  --output_dir /path/to/hf/checkpoint \
  --tokenizer_json_path tokenizers/allenai_dolma2.json

# OLMo to Hugging Face Transformers (OLMo 1)
python scripts/convert_olmo_to_hf_new.py \
  --input_dir /path/to/olmo/checkpoint \
  --output_dir /path/to/hf/checkpoint

# OLMo to HF OLMo format
python hf_olmo/convert_olmo_to_hf.py --checkpoint-dir /path/to/checkpoint

# Unshard sharded checkpoint
python scripts/unshard.py --input-dir /path/to/sharded --output-dir /path/to/unsharded

# Convert PyTorch to SafeTensors
python scripts/convert_pt_to_safetensors.py --checkpoint-dir /path/to/checkpoint
```

### Utility Scripts
```bash
# Show model size
python scripts/show_model_size.py configs/path/to/config.yaml

# Inspect training data
python scripts/inspect_train_data.py --data-path /path/to/data

# Run dataloader test
python scripts/run_dataloader.py configs/path/to/config.yaml

# Prepare memmap dataset
python scripts/prepare_memmap_dataset.py --input /path/to/data --output /path/to/memmap
```

## Architecture Overview

### Core Components

#### 1. Model Architecture (`olmo/model.py`)
- **OLMo**: Main transformer model class supporting various configurations
- **OLMoBlock** / **OLMoSequentialBlock**: Transformer blocks with optional activation checkpointing
- **LayerNorm** / **RMSLayerNorm**: Normalization layers
- **RotaryEmbedding**: RoPE positional embeddings
- **Activation layers**: GELU, ReLU, SwiGLU
- Supports Flash Attention, gradient checkpointing strategies (whole_layer, one_in_two, etc.)
- Block types: standard or sequential (with attention layer norm)

#### 2. Configuration System (`olmo/config.py`)
- **BaseConfig**: Base class with OmegaConf integration and path resolution utilities
- **ModelConfig**: Model architecture parameters (layers, heads, dimensions, etc.)
- **TrainConfig**: Complete training configuration (model, data, optimizer, scheduler, checkpointing)
- **DataConfig**: Data loading and preprocessing settings
- **OptimizerConfig** / **SchedulerConfig**: Optimization parameters
- **FSDPConfig** / **DDPConfig**: Distributed training settings
- Supports YAML-based configs with CLI overrides using OmegaConf

#### 3. Training (`olmo/train.py`)
- **Trainer**: Main training loop orchestrator
  - Handles FSDP/DDP distributed training
  - Manages checkpointing (save/load/resume)
  - Integrates with Weights & Biases for logging
  - Supports gradient accumulation and mixed precision
  - Includes speed monitoring and throughput tracking
- **SpeedMonitor**: Tracks tokens/sec, FLOPS, memory usage
- **LRMonitor**: Learning rate tracking

#### 4. Data Pipeline (`olmo/data/`)
- **MemMapDataset**: Memory-mapped dataset for efficient large-scale data loading
- **IterableDataset**: Wraps datasets for distributed streaming with shuffling
- **DataCollator**: Batching with padding and attention mask generation
- **CustomDatasetDataCollator**: For custom dataset formats
- Supports both file paths and labeled dataset mixing
- Instance filtering and document-aware batching

#### 5. Checkpointing (`olmo/checkpoint.py`)
- **Checkpointer** (abstract base class)
- **FullCheckpointer**: Unsharded checkpoints (model.safetensors, optim.safetensors, train.pt)
- **Sharded checkpointers**:
  - `torch_legacy`, `torch_new`: PyTorch distributed checkpointing
  - `local`: Local sharded format
  - `olmo_core`: OLMo-core format (recommended for new training)
- Supports saving/loading model state, optimizer state, and training state
- Automatic checkpoint rotation and management

#### 6. Optimization (`olmo/optim.py`)
- **Optimizer**: Wrapper around PyTorch optimizers with OLMo-specific features
- **Scheduler**: Learning rate schedulers (cosine with warmup, linear, constant)
- **BoltOnWarmupScheduler**: Adds warmup to any scheduler
- Supports selective weight decay (embeddings, norms, biases)

#### 7. Evaluation (`olmo/eval/`)
- **Evaluator**: Base evaluator class for in-training evaluation
- **DownstreamEvaluator**: For downstream task evaluation
- Integration with external evaluation repos (OLMo-Eval, olmes)

#### 8. Hugging Face Integration (`hf_olmo/`)
- Transformers-compatible implementation
- Supports AutoModel loading patterns
- Separate from core training code

### Training Configuration Flow

1. **Config Loading**: YAML config → OmegaConf → TrainConfig object
2. **Model Creation**: ModelConfig → OLMo model instance
3. **Data Loading**: DataConfig → MemMapDataset → IterableDataset → DataLoader
4. **Optimizer Setup**: OptimizerConfig + model parameters → Optimizer + Scheduler
5. **Distributed Setup**: FSDP/DDP wrapping based on strategy
6. **Training Loop**: Trainer coordinates forward/backward passes, checkpointing, logging

### Checkpoint Types

**OLMo Checkpoints** (native format):
- Unsharded: `config.yaml`, `model.safetensors`, `optim.safetensors`, `train.pt`
- Sharded: Multiple formats (torch_legacy, torch_new, local, olmo_core)
- Intermediate checkpoints available in CSV files under `configs/official-*/`

**Transformers Checkpoints**: For use with Hugging Face Transformers library

**HF OLMo Checkpoints**: Transformers-style format from `hf_olmo` package

### Distributed Training Strategies

- **FSDP** (FullyShardedDataParallel): Default for large models, memory efficient
  - Sharding strategies: FULL_SHARD, SHARD_GRAD_OP, HYBRID_SHARD
  - Mixed precision configurations
  - Wrap strategies: by_block, by_block_and_size, by_block_group
- **DDP** (DistributedDataParallel): For smaller models or specific use cases
- **Single GPU**: For development and small-scale training

### Model Variants and Training Stages

OLMo training follows a **two-stage procedure**:
1. **Stage 1**: Large-scale pretraining on web data (4-5T tokens)
2. **Stage 2**: Fine-tuning on high-quality data (50-300B tokens)
   - For 7B/13B: Multiple seeds + model averaging ("souping")

Official configs are in:
- `configs/official-0425/` (OLMo-2 1B)
- `configs/official-1124/` (OLMo-2 7B, 13B)
- Tiny models for testing in `configs/tiny/`

## Common Patterns

### Adding a New Model Configuration
1. Create a new YAML file in `configs/`
2. Specify model architecture in `model:` section
3. Configure data paths in `data:` section
4. Set optimizer and scheduler parameters
5. Define checkpoint saving strategy

### Custom Data Loading
1. Implement a dataset class or use existing MemMapDataset
2. Create a collate function if needed
3. Specify in config via `data.custom_dataset.name` and `data.custom_dataset.collate_fn`
4. Or use standard paths/datasets structure in DataConfig

### Adding Evaluation Metrics
1. Subclass `Evaluator` in `olmo/eval/evaluator.py`
2. Implement `evaluate()` method
3. Register in `build_evaluators()` function
4. Add config in TrainConfig under `evaluators:`

### Debugging Training Issues
1. Use `--dry_run` flag to test config without training
2. Start with tiny configs (`configs/tiny/`) for quick iteration
3. Check GPU memory with `peak_gpu_memory()` utility
4. Use `CUDA_VISIBLE_DEVICES=''` for CPU-only testing
5. Enable `NCCL_DEBUG=INFO` for distributed training issues

## Code Style

- Line length: 115 characters
- Formatter: Black
- Import sorting: isort with Black profile
- Linting: Ruff (ignores F403, F405, E501)
- Type checking: mypy with `ignore_missing_imports=true`
- All public API requires docstrings

## Project Structure

```
olmo/                    # Core library
├── model.py            # Model architecture
├── config.py           # Configuration classes
├── train.py            # Training loop
├── checkpoint.py       # Checkpoint management
├── optim.py            # Optimizers and schedulers
├── tokenizer.py        # Tokenizer utilities
├── data/               # Data loading
│   ├── memmap_dataset.py
│   ├── iterable_dataset.py
│   └── collator.py
└── eval/               # Evaluation
    ├── evaluator.py
    └── downstream.py

hf_olmo/                # Hugging Face integration
scripts/                # Utility scripts
configs/                # Training configurations
tests/                  # Test suite
```
