"""Dataset loading and tokenization for QLoRA fine-tuning."""

from datasets import load_dataset


def load_training_dataset(config):
    """Load the instruction dataset and keep the configured subset."""
    dataset = load_dataset(config["dataset"]["name"], split=config["dataset"]["split"])
    num_samples = config["dataset"]["num_samples"]
    if num_samples and num_samples < len(dataset):
        dataset = dataset.select(range(num_samples))
    print(f"Training samples: {len(dataset)}")
    print("Sample:", dataset[0]["text"][:300])
    return dataset


def tokenize_dataset(dataset, tokenizer, config):
    """Tokenize the text column with truncation and padding."""
    max_length = config["dataset"]["max_length"]

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
