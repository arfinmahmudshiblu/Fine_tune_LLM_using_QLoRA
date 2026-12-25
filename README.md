# Fine-Tuning an LLM with QLoRA

An end-to-end experiment in fine-tuning a large language model efficiently using **QLoRA (Quantized Low-Rank Adaptation)**. The base model is loaded in 4-bit precision and only a small set of LoRA adapter parameters is trained, which makes fine-tuning possible on a single free-tier GPU (Google Colab Tesla T4).

## Overview

| Item | Detail |
|---|---|
| Base model | [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) |
| Dataset | [timdettmers/openassistant-guanaco](https://huggingface.co/datasets/timdettmers/openassistant-guanaco) |
| Technique | QLoRA — 4-bit NF4 quantization + LoRA adapters |
| Frameworks | PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Datasets |
| Hardware | Google Colab, Tesla T4 GPU |
| Trainable parameters | 2,252,800 of 1,102,301,184 (0.20%) |

## Why QLoRA?

Full fine-tuning updates every parameter of a model and needs far more GPU memory than a free Colab instance provides. QLoRA solves this in two steps:

1. **Quantization** — the frozen base model is stored in 4-bit NF4 format with double quantization, so a 1.1B-parameter model fits comfortably on a T4.
2. **LoRA adapters** — small trainable matrices are attached to selected layers (`q_proj` and `v_proj`). Only these adapters (0.20% of all parameters) are updated during training.

## Dataset

The OpenAssistant Guanaco dataset contains instruction–response pairs formatted as:

```
### Human: <instruction> ### Assistant: <response>
```

- Full training split: **9,846 examples**
- This project trains on small subsets (100 and 200 examples) to compare how dataset size affects training loss under identical settings.

## Method

1. Install libraries: `datasets`, `transformers`, `accelerate`, `peft`, `bitsandbytes`, `trl`
2. Load the Guanaco dataset and inspect a sample
3. Configure 4-bit quantization (`nf4`, double quantization, float16 compute)
4. Load TinyLlama-1.1B-Chat with the quantization config
5. Load the tokenizer and set the pad token to the EOS token
6. Configure LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj` and `v_proj`
7. Tokenize the text with truncation and padding to a maximum length of 256
8. Train with Hugging Face `Trainer` and a causal language-modelling data collator
9. Plot the training loss curve, save the adapter and tokenizer, and test generation

### Training configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 5 |
| Per-device batch size | 1 |
| Gradient accumulation steps | 4 (effective batch size 4) |
| Learning rate | 2e-4 |
| Max sequence length | 256 |
| Precision | fp16 |
| Logging steps | 10 |

## Experiments

Two experiments were run with identical settings; only the number of training samples changed. The base model was reloaded fresh before Experiment 2 so both runs started from the same point.

| | Experiment 1 | Experiment 2 |
|---|---|---|
| Training samples | 100 | 200 |
| Epochs | 5 | 5 |
| Global steps | 125 | 250 |
| Training loss | **1.6788** | **1.5855** |
| Training runtime | 105.30 s | 201.50 s |
| Saved adapter | `tinyllama-qlora-exp1` | `tinyllama-qlora-exp2` |

### Findings

- Doubling the training data from 100 to 200 samples reduced the training loss from 1.6788 to 1.5855 under identical epochs and hyperparameters.
- The loss curves for both experiments decrease steadily, showing that the LoRA adapters learn the instruction format even though 99.80% of the model stays frozen.
- In qualitative tests with the same prompts (for example, *"Explain what is a variable in programming"*), the 200-sample model produced more structured answers than the 100-sample model.

## How to Run

Open the notebook `Fine_tune_LLM_using_QLoRA.ipynb` in Google Colab, select a **T4 GPU** runtime, and run the cells in order:

1. Install the required libraries
2. Load and inspect the dataset
3. Load the quantized base model and tokenizer
4. Attach the LoRA adapters
5. Run Experiment 1 (100 samples, 5 epochs)
6. Run Experiment 2 (200 samples, 5 epochs)
7. Compare the loss curves and test the fine-tuned models

```bash
pip install datasets transformers accelerate peft bitsandbytes trl
```

A CUDA GPU is required; the notebook checks for one and prints the device name before training.

## Project Structure

```
Fine_tune_LLM_using_QLoRA.ipynb   # Full experiment notebook (Colab)
tinyllama-qlora-exp1/             # Saved LoRA adapter — 100 samples
tinyllama-qlora-exp2/             # Saved LoRA adapter — 200 samples
results_exp1/                     # Training checkpoints — Experiment 1
results_exp2/                     # Training checkpoints — Experiment 2
```

## Limitations

- Training used only 100–200 of the 9,846 available examples, so this is a learning experiment, not a production fine-tune.
- Evaluation is qualitative (sample generations) plus training loss; no held-out perplexity or benchmark score is reported yet.
- Sequences were truncated at 256 tokens, so longer instruction–response pairs lose their endings during training.

## Next Steps

- Train on a larger subset (for example 1,000+ samples) and compare again
- Add held-out evaluation loss on the dataset's test split
- Try a larger base model and more LoRA target modules
- Split the notebook into modular files (`config.yaml`, `dataset.py`, `model.py`, `train.py`, `evaluate.py`) for a production-style project structure

## Author

**Arfin Mahmud** — Aspiring Data Scientist, MSc in Statistics (University of Chittagong)
[LinkedIn](https://www.linkedin.com/in/arfin-mahmud-data/) · [GitHub](https://github.com/arfinmahmudshiblu)

## Kaggle Notebook

The full project was also run on Kaggle (GPU T4): https://www.kaggle.com/code/arfin1403/fine-tune-llm-using-qlora-project
