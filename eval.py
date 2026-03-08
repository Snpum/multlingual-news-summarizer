from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer
import torch

print("📦 Loading dataset and model...")
dataset = load_from_disk("./data/xlsum_tokenized_mt5")
model_path = "./results/final_model_mt5"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
model.eval()

scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

def evaluate_sample(example):
    inputs = tokenizer(
        example["text"],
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
    pred = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    ref = example["summary"]
    scores = scorer.score(ref, pred)
    return {"predicted": pred, "reference": ref, "scores": scores}


print("🧠 Evaluating one sample...")
sample = dataset["test"][0]
result = evaluate_sample(sample)

print("\n🔹 Reference Summary:")
print(result["reference"])
print("\n🔹 Predicted Summary:")
print(result["predicted"])
print("\n🔹 ROUGE Scores:")
for k, v in result["scores"].items():
    print(f"{k}: Precision={v.precision:.4f}, Recall={v.recall:.4f}, F1={v.fmeasure:.4f}")
