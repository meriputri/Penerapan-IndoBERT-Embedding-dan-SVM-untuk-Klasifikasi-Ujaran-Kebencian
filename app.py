# ==========================================
# STREAMLIT - PREDIKSI UJARAN KEBENCIAN
# IndoBERT + SVM
# ==========================================

import streamlit as st
import torch
import numpy as np
import joblib
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import re
import string

# LOAD KAMUS NORMALISASI
normalized_word = pd.read_excel("dataset/new_kamusalay.xlsx")
normalized_word_dict = dict(zip(normalized_word['sebelum'], normalized_word['sesudah']))

# FUNGSI PREPROCESSING 
def remove_tweet_special(text):
    text = text.replace('\\t', " ").replace('\\n', " ").replace('\\u', " ").replace('\\', "")
    text = text.encode('ascii', 'ignore').decode('ascii')
    text = re.sub(
        r"(http\S+|https\S+|www\S+|t\.co\S+|bit\.ly\S+|tinyurl\S+|[\w\-]+\.(com|co|id|net|org|info|me)(\S+)?)",
        " ",
        text
    )
    text = re.sub(r"\burl\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"\bRT\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_byte_literals(text):
    return re.sub(r'\s*x[a-f0-9]{1,4}\s*', ' ', text, flags=re.IGNORECASE)

def remove_number(text):
    return re.sub(r"\d+", "", text)

def remove_punctuation(text):
    return re.sub(r'[{}]+'.format(re.escape(string.punctuation)), ' ', text)

def remove_whitespace_LT(text):
    return text.strip()

def remove_whitespace_multiple(text):
    return re.sub(r'\s+', ' ', text)

def remove_singl_char(text):
    text = re.sub(r'\b[a-zA-Z]\b(?=\s|$)', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def remove_user_rt(text):
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'\bRT\b', '', text)
    text = re.sub(r'\bUSER\b', '', text, flags=re.IGNORECASE)
    return re.sub('\s+', ' ', text).strip()

def normalized_term(document):
    tokens = document.split()
    return " ".join([normalized_word_dict.get(term, term) for term in tokens])

# Gabungkan preprocessing
def preprocess_text(text):
    text = remove_tweet_special(text)
    text = remove_byte_literals(text)
    text = remove_number(text)
    text = remove_punctuation(text)
    text = remove_whitespace_LT(text)
    text = remove_whitespace_multiple(text)
    text = remove_singl_char(text)
    text = remove_user_rt(text)
    text = text.lower()
    text = normalized_term(text)
    return text


# LOAD INDO-BERT & SVM
@st.cache_resource
def load_models():
    tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
    model = AutoModel.from_pretrained("indobenchmark/indobert-base-p1")
    svm_model = joblib.load("best_model_svm.pkl")
    return tokenizer, model, svm_model

tokenizer, indobert_model, svm_model = load_models()

# LABEL MAP
label_map = {
    "HF": "Hate Speech Fisik",
    "HA": "Hate Speech Agama",
    "HR": "Hate Speech Ras",
    "HG": "Hate Speech Gender"
}

# UI STREAMLIT
st.set_page_config(page_title="Deteksi Ujaran Kebencian", page_icon="🧠", layout="centered")
st.title("🧠 Deteksi Ujaran Kebencian Menggunakan IndoBERT + SVM")
st.write("Masukkan teks di bawah ini untuk mendeteksi jenis ujaran kebencian berdasarkan model IndoBERT + SVM.")

user_input = st.text_area("", height=150)

# PROSES PREDIKSI
if st.button("Prediksi"):
    if not user_input.strip():
        st.warning("⚠️ Masukkan teks terlebih dahulu!")
    else:
        # PREPROCESSING
        clean_text = preprocess_text(user_input)

        # TOKENISASI BERT
        encoded = tokenizer(
            [clean_text],
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )

        # EMBEDDING BERT
        with torch.no_grad():
            outputs = indobert_model(**encoded)

        cls_embedding = outputs.last_hidden_state[:, 0, :].numpy()

        # PREDIKSI SVM
        pred_class = svm_model.predict(cls_embedding)[0]
        pred_proba = svm_model.predict_proba(cls_embedding)[0]

        label_full = label_map.get(pred_class, pred_class)

        st.markdown("### 🧩 Hasil Prediksi")
        st.success(f"**{label_full}**")
        st.markdown(f"**Teks yang Diuji:** {user_input}")

        # Tabel probabilitas
        labels = svm_model.classes_
        label_full_list = [label_map.get(lbl, lbl) for lbl in labels]

        prob_df = pd.DataFrame({
            "Kelas": label_full_list,
            "Probabilitas (%)": np.round(pred_proba * 100, 2)
        })

        st.markdown("### 📊 Probabilitas Tiap Kelas")
        st.dataframe(prob_df)

        st.bar_chart(data=prob_df.set_index("Kelas"))

st.markdown("---")
st.caption("© 2025 Deteksi Ujaran Kebencian")
