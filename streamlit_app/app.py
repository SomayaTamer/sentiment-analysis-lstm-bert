import os
import re
import json
import pickle
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


st.set_page_config(page_title="Sentiment Analysis",page_icon="💬",layout="centered")
st.title("Sentiment Analysis")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS = os.path.join(BASE_DIR, "saved_models")
RNN_PATH = os.path.join(SAVED_MODELS, "rnn_model.keras")
LSTM_PATH = os.path.join(SAVED_MODELS, "lstm_model.keras")
TOKENIZER_PATH = os.path.join(SAVED_MODELS, "keras_tokenizer.pkl")
LABEL_ENCODER_PATH = os.path.join(SAVED_MODELS, "label_encoder.pkl")
CONFIG_PATH = os.path.join(SAVED_MODELS, "sequence_config.json")
BERT_PATH = os.path.join(SAVED_MODELS, "bert_sentiment_model")

@st.cache_resource
def load_nltk_resources():

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    stop_words = set(stopwords.words("english"))
    negation_words = {"not", "no", "nor", "never"}
    stop_words = stop_words - negation_words

    lemmatizer = WordNetLemmatizer()
    text_tokenizer = TreebankWordTokenizer()
    return stop_words, lemmatizer, text_tokenizer

stop_words, lemmatizer, text_tokenizer = load_nltk_resources()

def preprocess_text(text):

    if not text or not str(text).strip():return ""

    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ")
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text_tokenizer.tokenize(text)
    tokens = [
        word for word in tokens
        if word not in stop_words or word in {"not", "no", "nor", "never"}
    ]
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]
    return " ".join(tokens)

@st.cache_resource
def load_keras_tokenizer():
    with open(TOKENIZER_PATH, "rb") as file:tokenizer = pickle.load(file)
    return tokenizer
@st.cache_resource
def load_label_encoder():
    with open(LABEL_ENCODER_PATH, "rb") as file:encoder = pickle.load(file)
    return encoder
@st.cache_resource
def load_sequence_config():
    with open(CONFIG_PATH, "r") as file:config = json.load(file)
    return config
@st.cache_resource
def load_rnn_model():
    return tf.keras.models.load_model(RNN_PATH)
@st.cache_resource
def load_lstm_model():
    return tf.keras.models.load_model(LSTM_PATH)
@st.cache_resource
def load_bert_model():

    bert_tokenizer = AutoTokenizer.from_pretrained(BERT_PATH,local_files_only=True)
    bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_PATH,local_files_only=True)
    bert_model.to(DEVICE)
    bert_model.eval()

    return bert_tokenizer, bert_model

try:

    keras_tokenizer = load_keras_tokenizer()
    label_encoder = load_label_encoder()
    sequence_config = load_sequence_config()
    MAX_LEN = sequence_config["max_len"]
    class_names = label_encoder.classes_
except Exception as e:
    st.error(f"Error loading saved configuration files: {e}")
    st.stop()

model_choice = st.selectbox("Choose a sentiment analysis model:",["DistilBERT", "BiLSTM", "Simple RNN"])
user_text = st.text_area("Enter a tweet or any text:",placeholder="Example: I really love this product!",height=150)

if st.button("Predict Sentiment", type="primary"):
    if not user_text.strip():st.warning("Please enter some text first.")
    else:
        try:
            if model_choice == "DistilBERT":

                bert_tokenizer, bert_model = load_bert_model()

                inputs = bert_tokenizer(
                    user_text,
                    truncation=True,
                    padding="max_length",
                    max_length=128,
                    return_tensors="pt",
                    return_token_type_ids=False
                )

                inputs = {
                    key: value.to(DEVICE)
                    for key, value in inputs.items()
                }

                with torch.no_grad():

                    outputs = bert_model(**inputs)

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=1
                    ).cpu().numpy()[0]

            else:

                cleaned_text = preprocess_text(user_text)
                sequences = keras_tokenizer.texts_to_sequences(
                    [cleaned_text])

                padded_sequences = pad_sequences(sequences,maxlen=MAX_LEN,padding="post",truncating="post")

                if model_choice == "BiLSTM":model = load_lstm_model()
                else:model = load_rnn_model()

                probabilities = model.predict(
                    padded_sequences,
                    verbose=0
                )[0]

            predicted_index = int(np.argmax(probabilities))
            predicted_sentiment = label_encoder.inverse_transform([predicted_index])[0]
            confidence = float(probabilities[predicted_index])


            st.success("Prediction completed!")
            st.subheader("Prediction Result")
            st.markdown(f"### Predicted Sentiment: **{predicted_sentiment}**")
            st.metric(label="Confidence",value=f"{confidence * 100:.2f}%")
            st.subheader("Class Probabilities")

            probability_df = pd.DataFrame({
                "Sentiment": class_names,
                "Probability": probabilities * 100
            })

            probability_df["Probability"] = probability_df[
                "Probability"
            ].round(2)
            st.dataframe(probability_df,hide_index=True,use_container_width=True)
            st.bar_chart(probability_df.set_index("Sentiment"))
        except Exception as e:st.error(f"Prediction error: {e}")