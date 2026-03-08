from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

model_path = "./results/final_model_mt5"
print("📦 Loading model from", model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
model.eval()

def summarize(article):
    inputs = tokenizer(
        article,
        return_tensors="pt",
        truncation=True,
        max_length=384,
    )
    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            num_beams=4,
            max_length=96,
            early_stopping=True,
        )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# ✅ Example test
article = """
India launched a new space mission today. 
The mission aims to study the sun and its impact on Earth's climate.
"""
print("\n📰 Original Article:\n", article.strip())
print("\n🧾 Summary:\n", summarize(article))
