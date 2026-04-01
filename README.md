# Fine-Tuning LLaMA-2 with QLoRA

A Jupyter notebook demonstrating fine-tuning of Meta's LLaMA-2-7b model using QLoRA (Quantized Low-Rank Adaptation) technique for efficient fine-tuning on consumer GPUs.

## Overview

This project fine-tunes [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) on the [mlabonne/guanaco-llama2-1k](https://huggingface.co/datasets/mlabonne/guanaco-llama2-1k) dataset using:

- **QLoRA** - Quantized Low-Rank Adaptation for memory-efficient fine-tuning
- **bitsandbytes** - 4-bit quantization for reduced memory footprint
- **PEFT** - Parameter-Efficient Fine-Tuning with LoRA
- **TRL** - Transformer Reinforcement Learning library for SFT training

## Requirements

- Python 3.12+
- CUDA-capable GPU (optimized for 8GB VRAM)
- HuggingFace account with access to LLaMA-2 model

### Dependencies

```
accelerate>=1.13.0
bitsandbytes>=0.49.2
datasets>=4.6.1
python-dotenv>=1.0.0
hf-xet>=1.2.0
huggingface-hub>=0.36.0
peft>=0.18.1
tokenizers>=0.22.2
torch>=2.10.0
transformers>=4.51.0
trl>=0.16.0
```

## Installation

```bash
# Install dependencies
uv add --active -r requirements.txt

# Install PyTorch with CUDA (if using NVIDIA GPU)
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Notebook Structure

### Cell 1 — Imports

Imports all necessary libraries:

- `torch` - PyTorch for tensor operations
- `dotenv` - Environment variable management
- `huggingface_hub` - HuggingFace authentication
- `datasets` - Dataset loading
- `transformers` - Model and tokenizer
- `peft` - LoRA configuration
- `trl` - Supervised Fine-Tuning trainer

### Cell 2 — Authentication

Authenticates with HuggingFace Hub using token from `HF_TOKEN` environment variable.

### Cell 3 — Configuration

Defines all hyperparameters:

| Parameter                     | Value                        | Description                             |
| ----------------------------- | ---------------------------- | --------------------------------------- |
| `model_name`                  | `meta-llama/Llama-2-7b-hf`   | Base model to fine-tune                 |
| `dataset_name`                | `mlabonne/guanaco-llama2-1k` | Training dataset                        |
| `lora_r`                      | `64`                         | LoRA attention dimension                |
| `lora_alpha`                  | `16`                         | LoRA scaling parameter                  |
| `lora_dropout`                | `0.1`                        | Dropout probability                     |
| `per_device_train_batch_size` | `1`                          | Batch size per GPU (for 8GB VRAM)       |
| `gradient_accumulation_steps` | `4`                          | Effective batch size = 4                |
| `learning_rate`               | `2e-4`                       | AdamW learning rate                     |
| `num_train_epochs`            | `3`                          | Training epochs                         |
| `fp16`                        | `False`                      | Use FP16 training (RTX 3070 compatible) |

### Cell 4 — Load Model, Tokenizer and Train

1. Loads the dataset
2. Configures 4-bit quantization with `BitsAndBytesConfig`
3. Loads the quantized model
4. Sets up the LLaMA tokenizer
5. Configures LoRA with `LoraConfig`
6. Initializes `SFTTrainer` with `SFTConfig`
7. Runs `trainer.train()` to begin training

### Cell 5 — Save the Fine-Tuned Model

Saves the fine-tuned model and tokenizer to local directory.

## Memory Optimization

The notebook is optimized for GPUs with 8GB VRAM through:

- 4-bit quantization (bitsandbytes)
- LoRA adapters (PEFT) - only ~0.1% trainable parameters
- Gradient checkpointing
- Small batch size (1) with gradient accumulation (4)
- FP16 training disabled for RTX 3070 compatibility

## Usage

1. Set `HF_TOKEN` environment variable with your HuggingFace token
2. Open `fine_tuning.ipynb` in Jupyter or VS Code
3. Run cells sequentially
4. After training, the model is saved to `./llama-2-7b-chat-finetuned`

## Output

- Model checkpoints saved to `./results`
- Fine-tuned model saved to `./llama-2-7b-chat-finetuned`
- TensorBoard logs for monitoring training

## Notes

- The notebook uses empty tokens (`token=""`) which requires `HF_TOKEN` environment variable to be set
- GPU memory usage can be monitored with `torch.cuda.memory_allocated()`
- Clear GPU cache using `torch.cuda.empty_cache()` between runs
