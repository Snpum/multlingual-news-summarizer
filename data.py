import os
import multiprocessing
from datasets import load_dataset
from transformers import AutoTokenizer


model_name = "google/mt5-small"  # smaller & multilingual
tokenizer = AutoTokenizer.from_pretrained(model_name)

def preprocess(batch):
    inputs = tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=384,  # reduced for speed
    )
    labels = tokenizer(
        batch["summary"],
        truncation=True,
        padding="max_length",
        max_length=96,
    )
    inputs["labels"] = labels["input_ids"]
    return inputs

if __name__ == "__main__":
    multiprocessing.freeze_support()  # required for Windows executables

    # Load dataset
    print("📥 Loading dataset...")
    dataset = load_dataset("csebuetnlp/xlsum", "english")

    # Tokenize dataset
    print("🔄 Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        preprocess,
        batched=True,
        batch_size=100,
        num_proc=2,  # set to 1 if you still face multiprocessing issues
    )

    # Save tokenized data
    os.makedirs("./data", exist_ok=True)
    tokenized_dataset.save_to_disk("./data/xlsum_tokenized_mt5")

    print("✅ Data preparation complete! Saved at ./data/xlsum_tokenized_mt5")
