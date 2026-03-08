from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    TrainingArguments,
    Trainer,
)
from datasets import load_from_disk

print("📚 Loading tokenized dataset...")
dataset = load_from_disk("./data/xlsum_tokenized_mt5")

model_name = "google/mt5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="no",                # skip frequent eval for speed
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=2,     # small batch fits your GPU
    gradient_accumulation_steps=2,     # effectively batch_size=4
    num_train_epochs=2,                # start small (can increase later)
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100,
    save_total_limit=1,
    fp16=True,                         # enables mixed precision (RTX 3050 supports it)
    report_to="none",                  # disables wandb etc.
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"].select(range(1000)),   # small subset for faster training
    eval_dataset=dataset["validation"].select(range(200)),
    tokenizer=tokenizer,
)

print("🚀 Starting training...")
trainer.train()

save_dir = "./results/final_model_mt5"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)

print(f"✅ Training complete! Model saved at {save_dir}")
