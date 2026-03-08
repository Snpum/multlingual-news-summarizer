import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 
#MODEL_PATH = "google/mt5-small"#
MODEL_PATH = "csebuetnlp/mT5_multilingual_XLSum"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

def summarize(article: str) -> str:
    # Clean input & add prefix
    input_text = "summarize: " + " ".join(article.split())

    # Tokenize input
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    ).to(device)

    # Generate summary
    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            num_beams=4,
            max_length=150,
            min_length=30,
            no_repeat_ngram_size=3,
            length_penalty=2.0,
            early_stopping=True,
        )

    # Decode and clean
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    summary = summary.replace("<extra_id_0>", "").replace("<extra_id_1>", "").strip()

    # Fallback
    if not summary or summary == ".":
        summary = "⚠️ Unable to generate a proper summary. Try rephrasing the article or adjusting length."

    return summary


#  Streamlit UI
st.set_page_config(page_title="Multilingual News Summarizer", page_icon="📰", layout="centered")

st.title("📰 Multi-lingual News Summarizer")
st.markdown("Summarize news articles efficiently — lightweight, multilingual, and fast 🚀")

article = st.text_area("🗞️ Paste your news article below:", "", height=200)

if st.button("✨ Summarize"):
    if article.strip():
        with st.spinner("Generating summary..."):
            summary = summarize(article)
        st.success("✅ Summary generated!")
        st.subheader("🧾 Summary:")
        st.write(summary)
    else:
        st.warning("⚠️ Please paste an article before clicking 'Summarize'.")

# Footer
st.caption("Model: google/mt5-small | Fine-tuned on XL-Sum dataset")
