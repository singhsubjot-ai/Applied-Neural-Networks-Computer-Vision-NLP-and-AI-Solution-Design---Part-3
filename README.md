# Part 3: NLP and Sequence Modeling — Customer Support Sentiment Classification

## Overview
This project builds a complete NLP pipeline to classify customer support messages into three sentiment categories: **positive**, **neutral**, and **negative**. It compares traditional vectorization approaches (BoW, TF-IDF) with sequence-based deep learning (BiLSTM).

## Repository Structure
```
part-3-nlp-sequence-modeling/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── dataset_analysis.png
    ├── model_evaluation.csv
    ├── model_evaluation.png
    ├── model_comparison.png
    ├── lstm_training_curves.png
    └── sample_predictions.txt
```

## Dataset
| Property | Detail |
|---|---|
| File | `customer_support_text_classification.csv` |
| Target | `sentiment_label` (positive / neutral / negative) |
| Input | `customer_message` — free-text customer messages |
| Other | `channel`, `word_count`, `urgent_flag` |

## Setup
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
jupyter notebook notebook.ipynb
```

## Pipeline Overview

### Text Preprocessing
1. Lowercase all text
2. Remove special characters and numbers
3. Tokenize with NLTK
4. Remove English stopwords
5. Filter tokens shorter than 3 characters

### Vectorization Methods
| Method | Description |
|---|---|
| Bag of Words | Word frequency counts (CountVectorizer, top 5000 features) |
| TF-IDF | Term frequency × inverse document frequency with bigrams |
| Sequence (LSTM) | Keras Tokenizer → padded integer sequences → Embedding layer |

### Why Text Must Be Vectorized
Neural networks and traditional ML models operate exclusively on numerical data. Text must be converted to vectors so that mathematical operations (dot products, gradients) can be computed over it. Vectorization also forces dimensionality reduction — raw text has infinite vocabulary; vectors have fixed, bounded dimensions.

## Models Compared
| Model | Vectorizer | Expected Accuracy |
|---|---|---|
| Logistic Regression | TF-IDF (1+2-gram) | ~80–85% |
| Naive Bayes | Bag of Words | ~75–80% |
| Bidirectional LSTM | Learned Embedding | ~82–88% |

## BiLSTM Architecture
```
Input Sequence (max_len=100)
      │
Embedding(10000, 64)       ← learns word representations
      │
Bidirectional LSTM(64)     ← captures left and right context
      │
Dropout(0.4)
      │
Dense(64, ReLU)
      │
Dense(3, Softmax)          ← 3-class sentiment output
```

## Reflection

### Why RNNs Struggle with Long-Term Dependencies
RNNs process tokens one-by-one, carrying forward a fixed-size hidden state. For long messages, gradients must flow back through many time steps during training — this causes **gradient vanishing**, meaning early words have near-zero influence on the final prediction.

### How LSTMs Solve the Memory Problem
LSTMs use gated memory cells:
- **Forget gate** — controls what old information to discard
- **Input gate** — controls what new information to write to memory
- **Output gate** — controls what memory to expose as the hidden state

This enables the model to selectively retain relevant context across hundreds of tokens.

### What Attention Solves
In encoder-decoder sequence models, a single bottleneck context vector must carry all source information — this degrades for long inputs. **Attention** allows the decoder to compute a weighted sum over all encoder hidden states at each step, dynamically focusing on the most relevant source tokens.

### Why Transformers Are the Foundation of Modern NLP
Transformers replace sequential computation with parallelizable **multi-head self-attention**:
1. Every token attends to every other token in O(1) steps (vs. O(n) for RNN)
2. No sequential bottleneck → scales to billions of parameters
3. Pre-training on massive corpora (BERT, GPT-4) → general-purpose language understanding

Modern Generative AI (ChatGPT, Gemini, Claude) is entirely transformer-based.
