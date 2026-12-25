"""Training entry point: connects config, dataset, and model."""

import torch
import yaml
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

from dataset import load_training_dataset, tokenize_dataset
from model import load_model_and_tokenizer


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    model, tokenizer = load_model_and_tokenizer(config)
    dataset = load_training_dataset(config)
    tokenized = tokenize_dataset(dataset, tokenizer, config)

    training_args = TrainingArguments(
        output_dir=config["training"]["output_dir"],
        per_device_train_batch_size=config["training"]["per_device_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        num_train_epochs=config["training"]["epochs"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        fp16=config["training"]["fp16"],
        seed=config["training"]["seed"],
        report_to="none",
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    result = trainer.train()
    print(f"Global steps: {result.global_step}")
    print(f"Training loss: {result.training_loss:.4f}")

    adapter_dir = config["output"]["adapter_dir"]
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
