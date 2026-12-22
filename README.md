# 💬 Sentiment Analysis Using Deep Learning & Transformers

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.12-blue?logo=python](https://img.shields.io/badge/Python-3.12-blue?logo=python)" />
&#x20; \<img src="[https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit)" />
&#x20; \<img src="[https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)" />
&#x20; \<img src="[https://img.shields.io/badge/PyTorch-Transformers-red?logo=pytorch](https://img.shields.io/badge/PyTorch-Transformers-red?logo=pytorch)" />
&#x20; \<img src="[https://img.shields.io/badge/Task-Text%20Classification-purple](https://img.shields.io/badge/Task-Text%20Classification-purple)" />
\</p>

\<p align="center">
&#x20; A deep learning application that classifies tweets and text into Positive, Negative, and Neutral sentiments using three different neural network architectures.
\</p>

---

## 🎥 Application Demo

Watch the complete demonstration of the Sentiment Analysis application:

[GitHub-generated video URL goes here]

## 📌 Table of Contents

- [📖 Project Overview](#-project-overview)
- [🎯 Project Objectives](#-project-objectives)
- [📊 Dataset](#-dataset)
- [🧹 Data Preprocessing](#-data-preprocessing)
- [🤖 Models Implemented](#-models-implemented)
- [📈 Model Evaluation](#-model-evaluation)
- [🖥️ Application Demo](#️-application-demo)
- [📸 Screenshots](#-screenshots)
- [🗂️ Project Structure](#️-project-structure)
- [⚙️ Installation and Setup](#️-installation-and-setup)
- [🚀 Running the Application](#-running-the-application)
- [🛠️ Technologies Used](#️-technologies-used)
- [👩‍💻 Author](#-author)

---

## 📖 Project Overview

This project focuses on **Sentiment Analysis**, a Natural Language Processing (NLP) task that identifies the emotional tone expressed in text.

The application analyzes a given tweet or text and predicts whether its sentiment is:

- 🟢 **Positive**
- 🔴 **Negative**
- 🟡 **Neutral**

Three different deep learning approaches were implemented and evaluated:

1. Simple Recurrent Neural Network (Simple RNN)
2. Bidirectional Long Short-Term Memory (BiLSTM)
3. DistilBERT (Transformer-based model)

A Streamlit web application was developed to allow users to interact with the trained models, enter their own text, and view predictions along with confidence scores and class probabilities.

## 🎯 Project Objectives

- Understand and implement different approaches to sentiment classification.
- Apply text preprocessing and tokenization techniques.
- Explore how recurrent neural networks process sequential text data.
- Implement and evaluate Simple RNN and BiLSTM architectures.
- Apply transfer learning using a pretrained DistilBERT model.
- Compare model performance using accuracy and Macro F1-score.
- Develop an interactive web application for real-time sentiment prediction.

## 📊 Dataset

The project uses the **COVID-19 Twitter Sentiment Dataset**.

The dataset contains tweets related to COVID-19 and their corresponding sentiment labels.

Original sentiment labels were mapped into three main categories:

| Sentiment | Encoded Label |
| --------- | ------------: |
| Negative  |             0 |
| Neutral   |             1 |
| Positive  |             2 |

### Dataset Distribution

| Sentiment | Number of Tweets |
| --------- | ---------------: |
| Positive  |           18,046 |
| Negative  |           15,398 |
| Neutral   |            7,713 |
| **Total** |       **41,157** |

### Train-Test Split

The dataset was divided using a stratified 80/20 split to preserve the class distribution.

| Split    | Samples |
| -------- | ------: |
| Training |  32,925 |
| Testing  |   8,232 |

## 🧹 Data Preprocessing

Text preprocessing was applied to prepare the data for the recurrent neural network models.

The preprocessing pipeline included:

1. Converting text to lowercase.
2. Removing URLs and HTML tags.
3. Removing user mentions.
4. Converting emojis into text descriptions.
5. Expanding contractions.
6. Removing unnecessary numbers and special characters.
7. Removing stopwords while preserving negation words such as "not", "no", and "never".
8. Applying lemmatization.
9. Tokenization and sequence padding.

### Model-Specific Input Processing

Different models require different input representations:

| Model      | Input Representation                      |
| ---------- | ----------------------------------------- |
| Simple RNN | Tokenized and padded sequences            |
| BiLSTM     | Tokenized and padded sequences            |
| DistilBERT | Transformer tokenizer and attention masks |

**Note:** DistilBERT uses the original, uncleaned text rather than the preprocessing pipeline used for the RNN and BiLSTM models.

## 🤖 Models Implemented

### 1. Simple RNN

A basic recurrent neural network that processes text sequentially, maintaining information from previous words through its hidden state.

It serves as a baseline model for comparison.

### 2. Bidirectional LSTM (BiLSTM)

A Long Short-Term Memory network that processes sequences in both forward and backward directions.

This allows the model to capture contextual information from both preceding and following words, making it more effective at understanding sentence context.

### 3. DistilBERT

DistilBERT is a lightweight Transformer-based language model derived from BERT.

The pretrained `distilbert-base-uncased` model was fine-tuned for three-class sentiment classification.

Unlike traditional recurrent models, DistilBERT uses self-attention to capture relationships between words across the input sequence.

It achieved the best performance among the three implemented models.

## 📈 Model Evaluation

The models were evaluated using:

- **Accuracy:** Measures the percentage of correctly classified samples.
- **Macro F1-score:** Calculates the F1-score independently for each class and averages them equally, providing a balanced evaluation across sentiment categories.

### Performance Comparison

| Model          |   Accuracy | Macro F1-score |
| -------------- | ---------: | -------------: |
| Simple RNN     |     43.84% |         20.32% |
| BiLSTM         |     84.31% |         82.88% |
| **DistilBERT** | **91.21%** |     **90.45%** |

### 📊 Accuracy Comparison

| Model      | Accuracy |
| ---------- | -------: |
| Simple RNN |   43.84% |
| BiLSTM     |   84.31% |
| DistilBERT |   91.21% |

### 🏆 Best Performing Model: DistilBERT

DistilBERT achieved the highest accuracy and Macro F1-score.

The results demonstrate the advantage of contextual representations and Transformer-based architectures for sentiment classification compared with the recurrent neural network baseline.

## 🖥️ Application Demo

The project includes an interactive Streamlit application where users can:

- Select between Simple RNN, BiLSTM, and DistilBERT.
- Enter any tweet or text.
- Generate sentiment predictions.
- View the predicted sentiment.
- View the prediction confidence.
- Compare probabilities across the three sentiment classes.

### 🎥 Demo Video

[▶️ Watch the complete application demo](demo/streamlit-app.webm)

## 📸 Screenshots

The following screenshots demonstrate predictions from all three models.

### 🔵 Simple RNN

| Negative | Neutral | Positive |
| -------- | ------- | -------- |
|          |         |          |

### 🟣 BiLSTM

| Negative | Neutral | Positive |
| -------- | ------- | -------- |
|          |         |          |

### 🟠 DistilBERT

| Negative | Neutral | Positive |
| -------- | ------- | -------- |
|          |         |          |

## 🗂️ Project Structure

The repository is organized as follows:

```text
sentiment-analysis-lstm-bert/
│
├── NLP_Sentiment.ipynb
│
├── app_screenshots/
│   ├── BiLSTM_Negative.png
│   ├── BiLSTM_Neutral.png
│   ├── BiLSTM_Positive.png
│   ├── DistilBERT_Neutral.png
│   ├── DistillBERT_Negative.png
│   ├── DistillBERT_Positive.png
│   ├── SimpleRNN_Negative.png
│   ├── SimpleRNN_Neutral.png
│   └── SimpleRNN_Positive.png
│
├── demo/
│   └── streamlit-app.webm
│
└── streamlit_app/
    │
    ├── app.py
    ├── requirements.txt
    ├── .gitignore
    ├── .gitattributes
    │
    └── saved_models/
        ├── rnn_model.keras
        ├── lstm_model.keras
        ├── keras_tokenizer.pkl
        ├── label_encoder.pkl
        ├── sequence_config.json
        │
        └── bert_sentiment_model/
            ├── config.json
            ├── model.safetensors
            ├── special_tokens_map.json
            ├── tokenizer.json
            ├── tokenizer.model
            ├── tokenizer_config.json
            ├── training_args.bin
            └── vocab.txt
```

**Folder descriptions:**

| File / Folder                    | Description                                                   |
| -------------------------------- | ------------------------------------------------------------- |
| `NLP_Sentiment.ipynb`            | Notebook containing the model development and experimentation |
| `app_screenshots/`               | Screenshots of model predictions                              |
| `demo/`                          | Recorded application demonstration                            |
| `streamlit_app/app.py`           | Streamlit application                                         |
| `streamlit_app/requirements.txt` | Python dependencies                                           |
| `saved_models/`                  | Trained models and supporting files                           |
| `bert_sentiment_model/`          | Fine-tuned DistilBERT model and tokenizer files               |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SomayaTamer/sentiment-analysis-lstm-bert.git
```

### 2. Navigate to the Application Folder

```bash
cd sentiment-analysis-lstm-bert/streamlit_app
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

**Important:** The repository uses Git LFS for the DistilBERT model weights. Make sure Git LFS is installed and initialized before cloning so the actual model file is downloaded rather than just its pointer.

## 🚀 Running the Application

From inside the `streamlit_app` folder, execute:

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

Choose a model, enter a tweet, and click **Predict Sentiment** to see the result.

## 🛠️ Technologies Used

| Category             | Technologies                    |
| -------------------- | ------------------------------- |
| Programming Language | Python                          |
| Data Manipulation    | NumPy, Pandas                   |
| Machine Learning     | Scikit-learn                    |
| Deep Learning        | TensorFlow, Keras, PyTorch      |
| NLP                  | NLTK, Hugging Face Transformers |
| Text Processing      | Emoji, Contractions             |
| Models               | Simple RNN, BiLSTM, DistilBERT  |
| Web Application      | Streamlit                       |
| Version Control      | Git, GitHub, Git LFS            |

## 👩‍💻 Author

**Somaya Tamer**

AI Student | Interested in Artificial Intelligence, Machine Learning, and Natural Language Processing.

GitHub: [@SomayaTamer](https://github.com/SomayaTamer)

---

\<p align="center">   ⭐ If you found this project interesting, consider giving the repository a star! \</p>

\<p align="center">   Made with ❤️ and Python \</p>
