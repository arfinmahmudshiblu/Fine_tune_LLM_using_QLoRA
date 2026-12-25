"""Qualitative evaluation: generate answers with the fine-tuned adapter."""

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROMPTS = [
    "### Human: Explain what is a variable in programming. ### Assistant:",
    "### Human: What is machine learning in simple words? ### Assistant:",
]


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    adapter_dir = config["output"]["adapter_dir"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model"]["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    tokenizer.pad_token = tokenizer.eos_token

    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )
        print("\n" + tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
