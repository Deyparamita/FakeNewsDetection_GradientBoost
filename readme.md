# 📰 Fake News Detection using Gradient Boosting and Gensim Word2Vec Embeddings

## 📖 Overview
This project aims to **detect fake news** using **machine learning** techniques.  
The model leverages **Word2Vec embeddings** (via the Gensim library) to represent text data and applies a **Gradient Boosting Classifier** for classification.  

By combining distributed word representations with a powerful ensemble learning method, this model achieves high accuracy in distinguishing **real** and **fake** news articles.

---

## 🧠 Key Concepts
- **Word2Vec (Gensim):** Converts words into dense vector representations capturing semantic meaning.
- **Gradient Boosting:** An ensemble ML algorithm that builds a strong model from a collection of weak learners (decision trees).
- **Text Preprocessing:** Tokenization, stopword removal, and cleaning of text for model readiness.
- **Evaluation Metrics:** Accuracy, Precision, Recall, and F1-Score to assess performance.

---

## 🧩 Dataset
- Dataset contains labeled news articles categorized as `Fake` or `Real`. Later labeled Fake news as 0 and Real news as 1

---

## ⚙️ Project Workflow

1. **Load and Label the Dataset**
   - Load the dataset containing fake and real news articles.
   - Map the categorical labels (`Fake`, `Real`) to numeric values (`0`, `1`).

2. **Text Preprocessing using spaCy**
   - Use the **`en_core_web_lg`** spaCy model for tokenization, lemmatization, and stopword removal.
   - Remove punctuation and unnecessary symbols.
   - Extract meaningful tokens (lemmas) from each article.

3. **Vectorization using Pre-trained Word2Vec**
   - For each preprocessed text, generate a numerical vector using **Gensim’s Word2Vec** model.
   - Compute the **mean vector representation** of all words in an article to form a single fixed-length vector.

4. **Train-Test Split**
   - Split the dataset into training and testing sets (80–20 ratio) using `train_test_split`.
   - Reshape the vector arrays for compatibility with the Gradient Boosting model.

5. **Model Training using Gradient Boosting Classifier**
   - Initialize and train a **GradientBoostingClassifier** from scikit-learn.
   - Fit the model using the 2D vectorized feature matrices (`x_train_2d`, `y_train`).

6. **Model Evaluation**
   - Predict on the test set and generate a **classification report**.
   - Evaluate the model on metrics like **accuracy, precision, recall, and F1-score** to assess performance.

---

## 🧾 Model Performance
![classification_report](./image.png)

📊 **Total samples:** 9900
- Fake news: 5000
- Real news: 4900 

---

## 🧰 Technologies Used
- **Python**
- **Gensim**
- **Scikit-learn**
- **Pandas**
- **NumPy**
- **Spacy**

---

