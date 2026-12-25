# Fine-Tuning an LLM with QLoRA

An end-to-end project on fine-tuning a large language model (LLM) efficiently with **QLoRA (Quantized Low-Rank Adaptation)**. The base model is loaded in 4-bit precision and only a small set of LoRA adapter parameters is trained, so the whole experiment runs on a single free-tier GPU (Tesla T4 on Kaggle / Google Colab).

**Kaggle notebook (public, with outputs):** https://www.kaggle.com/code/arfin1403/fine-tune-llm-using-qlora-project

---

## Short Report

### 1. Topic Chosen and Why

I chose **Topic 1: LLM Fine-tuning with QLoRA**.

Large language models are usually too big to fine-tune on ordinary hardware: updating every parameter of even a 1.1-billion-parameter model needs far more GPU memory than a free-tier GPU provides. QLoRA solves this problem in two steps:

1. **Quantization** — the frozen base model is stored in 4-bit NF4 format with double quantization, so it fits comfortably on a T4 GPU.
2. **LoRA adapters** — small trainable matrices are attached to selected layers (`q_proj` and `v_proj`). Only these adapters — about **0.2–0.4% of all parameters** — are updated during training.

I chose this topic because it connects my Statistics background with modern machine learning, and because it is the standard practical way to adapt an LLM to a specific task with limited computing resources. It also let me practise building a **modular, production-style project** instead of one long notebook script.

### 2. Dataset Description

I used the **OpenAssistant Guanaco** dataset ([`timdettmers/openassistant-guanaco`](https://huggingface.co/datasets/timdettmers/openassistant-guanaco) on Hugging Face), the same dataset used in the original QLoRA paper's experiments.

- It contains **instruction–response pairs**: a human instruction followed by an assistant's answer.
- Full training split: **9,846 examples**
- Each example is a single text field formatted as:

  ```
  ### Human: <instruction> ### Assistant: <response>
  ```

- For this project I trained on small subsets (100 and 200 examples) so that experiments finish quickly on a free GPU and so I could compare how dataset size affects training loss under identical settings.

### 3. How I Implemented It

The project is organised as **7 modular files**, each with one clear responsibility:

| File | Responsibility |
|---|---|
| `config.yaml` | All parameters in one place: model, LoRA, dataset and training settings |
| `dataset.py` | Dataset loading and tokenization |
| `model.py` | Base model loading with 4-bit quantization and LoRA adapters |
| `train.py` | Training loop — connects config, dataset and model |
| `evaluate.py` | Testing — generates answers with the fine-tuned adapter |
| `requirements.txt` | Library list |
| `README.md` | This report and how to run the project |

**Implementation steps:**

1. **Configuration first** — every setting (model name, dataset, sample size, epochs, learning rate, LoRA rank) lives in `config.yaml`, so experiments can be changed without editing code.
2. **Dataset loading** (`dataset.py`) — the Guanaco dataset is loaded from Hugging Face, the configured subset is selected, and the text is tokenized with truncation and padding to a maximum length of 256 tokens.
3. **Model loading** (`model.py`) — TinyLlama-1.1B-Chat-v1.0 is loaded with a BitsAndBytes 4-bit NF4 quantization config (double quantization, float16 compute), prepared for k-bit training, and LoRA adapters are attached (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj` and `v_proj`). The tokenizer's pad token is set to the EOS token.
4. **Training** (`train.py`) — Hugging Face `Trainer` with a causal language-modelling data collator trains only the adapter parameters. The trained adapter and tokenizer are saved at the end.
5. **Evaluation** (`evaluate.py`) — the base model is reloaded in 4-bit, the saved adapter is attached with PEFT, and answers are generated for sample prompts.
6. **Kaggle notebook** — the same 7 files are created inside a Kaggle notebook, then `train.py` and `evaluate.py` are run end to end on a GPU T4, so the full pipeline and its outputs can be seen in one place.

**Training configuration:**

| Hyperparameter | Value |
|---|---|
| Base model | TinyLlama-1.1B-Chat-v1.0 |
| Epochs | 5 |
| Per-device batch size | 1 |
| Gradient accumulation steps | 4 (effective batch size 4) |
| Learning rate | 2e-4 |
| Max sequence length | 256 |
| Precision | fp16 |
| Logging steps | 10 |

### 4. Results

Two experiments were first run in Google Colab with identical settings; only the number of training samples changed. The base model was reloaded fresh before Experiment 2 so both runs started from the same point. The modular project was then run end to end on Kaggle.

| | Experiment 1 (Colab) | Experiment 2 (Colab) | Modular project (Kaggle) |
|---|---|---|---|
| Training samples | 100 | 200 | 200 |
| Epochs | 5 | 5 | 5 |
| Global steps | 125 | 250 | 250 |
| Training loss | **1.6788** | **1.5855** | **1.5852** |
| Training runtime | 105.30 s | 201.50 s | ~300 s |
| Hardware | Tesla T4 | Tesla T4 | Tesla T4 |

**Findings:**

- Doubling the training data from 100 to 200 samples reduced the training loss from **1.6788 to 1.5855** under identical epochs and hyperparameters.
- The Kaggle run of the modular project reproduced the 200-sample result (loss **1.5852**), which confirms the modular code behaves the same as the original notebook.
- The loss decreases steadily during training, showing that the LoRA adapters learn the instruction format even though more than 99.5% of the model stays frozen.
- In qualitative tests with the same prompts (for example, *"Explain what is a variable in programming"* and *"What is machine learning in simple words?"*), the fine-tuned model produced structured, on-topic answers.

### 5. Problems Faced and How I Solved Them

| Problem | Solution |
|---|---|
| **GPU memory** — full fine-tuning of a 1.1B model does not fit on a free T4 GPU. | Used QLoRA: 4-bit NF4 quantization with double quantization for the frozen base model, and trained only the small LoRA adapters. |
| **No padding token** — the TinyLlama tokenizer has no dedicated pad token, which breaks batched training. | Set the pad token to the EOS token (`tokenizer.pad_token = tokenizer.eos_token`). |
| **Very small effective batch** — batch size 1 alone makes training noisy and slow to converge. | Used gradient accumulation (4 steps), giving an effective batch size of 4 while keeping memory use low. |
| **Long examples** — some instruction–response pairs are much longer than others and would exceed memory. | Truncated and padded every example to a fixed maximum length of 256 tokens during tokenization. |
| **Comparing experiments fairly** — after Experiment 1, the model already contained trained adapters, so Experiment 2 would not start from the same point. | Reloaded the base model fresh before Experiment 2, keeping all other settings identical. |
| **Settings scattered in code** — changing sample size or epochs meant editing several places in the notebook. | Moved every parameter into `config.yaml` and split the code into modular files (`dataset.py`, `model.py`, `train.py`, `evaluate.py`), so one config change reruns the whole experiment. |
| **Kaggle environment** — the notebook needs a GPU and internet access to install libraries and download the model and dataset. | Enabled the GPU T4 accelerator and internet in the Kaggle notebook settings, and installed the required libraries in the first cell. |

---

## Overview

| Item | Detail |
|---|---|
| Base model | [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) |
| Dataset | [timdettmers/openassistant-guanaco](https://huggingface.co/datasets/timdettmers/openassistant-guanaco) |
| Technique | QLoRA — 4-bit NF4 quantization + LoRA adapters |
| Frameworks | PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Datasets |
| Hardware | Tesla T4 GPU (Kaggle / Google Colab) |
| Kaggle notebook | https://www.kaggle.com/code/arfin1403/fine-tune-llm-using-qlora-project |

## Project Structure

```
config.yaml        # All parameters (model, LoRA, dataset, training)
dataset.py         # Dataset loading and tokenization
model.py           # 4-bit model loading + LoRA adapters
train.py           # Training loop
evaluate.py        # Testing with the fine-tuned adapter
requirements.txt   # Library list
README.md          # Short report and how to run
```

The files connect in this order: `config.yaml` holds the settings → `dataset.py` loads the data and `model.py` builds the model → `train.py` connects them and trains → `evaluate.py` tests the saved adapter.

## How to Run

A CUDA GPU is required (for example, a free T4 on Kaggle or Google Colab).

```bash
pip install -r requirements.txt
python train.py      # trains the LoRA adapter and saves it
python evaluate.py   # generates answers with the fine-tuned model
```

Or simply open the [Kaggle notebook](https://www.kaggle.com/code/arfin1403/fine-tune-llm-using-qlora-project), enable a GPU accelerator, and run all cells in order.

## Limitations

- Training used only 100–200 of the 9,846 available examples, so this is a learning experiment, not a production fine-tune.
- Evaluation is qualitative (sample generations) plus training loss; no held-out perplexity or benchmark score is reported yet.
- Sequences were truncated at 256 tokens, so longer instruction–response pairs lose their endings during training.

## Next Steps

- Train on a larger subset (for example 1,000+ samples) and compare again
- Add held-out evaluation loss on the dataset's test split
- Try a larger base model and more LoRA target modules

## Author

**Arfin Mahmud** — Aspiring Data Scientist, MSc in Statistics (University of Chittagong)
[LinkedIn](https://www.linkedin.com/in/arfin-mahmud-data/) · [GitHub](https://github.com/arfinmahmudshiblu) · [Kaggle](https://www.kaggle.com/arfin1403)
