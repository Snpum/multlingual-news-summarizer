# 📰 Multi-lingual News Summarizer

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io/)
[![HuggingFace](https://img.shields.io/badge/Transformers-HuggingFace-orange)](https://huggingface.co/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/)

A lightweight, fast, and multilingual news summarization web application built with Streamlit and HuggingFace Transformers. This project uses a fine-tuned version of Google's **mT5-small** model on the **XL-Sum** dataset to accurately summarize news articles across multiple languages.

---

## ✨ Features

- **Multilingual Support:** Capable of summarizing news articles in multiple languages natively supported by mT5.
- **Fast Inference:** Optimized tokenizer and small parameter model sizes for quick generation.
- **Interactive UI:** A highly intuitive, single-page Streamlit web app.
- **End-to-End Pipeline:** Includes everything from tokenizing custom datasets, fine-tuning the model, evaluating ROUGE scores, and running inference.

---

## 🛠️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/snehithdasari/multlingual-news-summarizer.git
cd multlingual-news-summarizer
```

### 2. Create a virtual environment (Recommended)
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate
```

### 3. Install dependencies
Install all required libraries including PyTorch, HuggingFace Transformers, and Streamlit:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

This repository contains an end-to-end pipeline split into sequential scripts. If you want to train the model from scratch, run the files in the following order:

### 1. Data Processing
Downloads and tokenizes the XL-Sum dataset.
```bash
python data.py
```

### 2. Model Training (Fine-Tuning)
Fine-tunes the `google/mt5-small` model on the downloaded dataset. The trained model is saved locally to `./results/final_model_mt5`. 
*(Note: A GPU is highly recommended for this step.)*
```bash
python train.py
```

### 3. Evaluation
Evaluates the fine-tuned model's performance on the test dataset utilizing ROUGE metrics (Precision, Recall, F1).
```bash
python eval.py
```

### 4. CLI Inference
Test the summarizer directly from your terminal.
```bash
python inference.py
```

### 5. Launch the Web Application
Start the Streamlit user interface to paste articles and view generated summaries interactively.
```bash
streamlit run app.py
```

---

## 📂 Project Structure

```plaintext
├── app.py                  # Streamlit frontend web application
├── data.py                 # Script to download and tokenize the dataset
├── train.py                # Script to fine-tune the mT5 model
├── eval.py                 # Script to compute ROUGE evaluation metrics
├── inference.py            # Script for quick CLI summarization testing
├── model.py                # Utility script to pre-load and save the base model
├── requirements.txt        # Required Python packages
└── .gitignore              # Ignored files (models, datasets, venv, etc.)
```

---

## ⚙️ Model Details

- **Architecture:** `google/mt5-small`
- **Dataset:** `csebuetnlp/xlsum`
- **Evaluation Metric:** ROUGE Scores

> **Note:** The `results/` folder (holding the generated model weights) and `data/` folder are excluded from this repository via `.gitignore` due to file size constraints. You must run `train.py` locally to generate them, or download the pre-trained weights from HuggingFace directly.