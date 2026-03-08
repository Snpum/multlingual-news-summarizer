from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


model_name = "google/mt5-small"

print("📦 Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

model.save_pretrained("./results/final_model_mt5")
tokenizer.save_pretrained("./results/final_model_mt5")

print("✅ Model loaded and saved successfully at ./results/final_model_mt5")
