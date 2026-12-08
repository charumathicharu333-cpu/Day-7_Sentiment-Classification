# Day 7 – Sentiment Classification using SVM

## 📌 Project Overview

This project implements a Machine Learning model using Support Vector Machine (SVM) to classify customer reviews into Positive and Negative sentiments.

The model uses Natural Language Processing (NLP) techniques and TF-IDF Vectorization to convert text reviews into numerical features before classification.

## 🎯 Objectives

- Understand text sentiment classification.
- Perform text feature extraction using TF-IDF.
- Train a Support Vector Machine (SVM) classifier.
- Predict sentiments from customer reviews.
- Evaluate model performance using accuracy and a confusion matrix.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- TF-IDF Vectorizer
- Linear Support Vector Machine (LinearSVC)

## 📂 Project Structure

```text
Day7_Sentiment_Classification/
│
├── sentiment.csv
├── sentiment_classifier.py
└── README.md
```

## 📊 Dataset Description

The project uses a sample dataset containing 20 customer reviews.

Dataset columns:

- `review` – Customer feedback text.
- `sentiment` – Sentiment label (positive or negative).

## ⚙️ Model Workflow

1. Load the sentiment dataset.
2. Separate review text and sentiment labels.
3. Split the dataset into training and testing sets.
4. Convert text into numerical features using TF-IDF.
5. Train the Linear SVM classifier.
6. Predict sentiments for test reviews.
7. Evaluate performance using accuracy and a confusion matrix.
8. Classify new customer reviews.

## 📈 Model Evaluation

The model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix

**Note:** The initial dataset contains only 20 sample reviews. Therefore, the evaluation results are for learning and demonstration purposes, not real-world performance.

## ▶️ How to Run the Project

### 1. Install Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
```

### 2. Run the Python File

```bash
python sentiment_classifier.py
```

## 💡 Sample Predictions

| Customer Review | Expected Sentiment |
|---|---|
| This product is amazing and excellent | Positive |
| Very poor quality and waste of money | Negative |
| I am happy with this purchase | Positive |

## 🎓 Learning Outcomes

- Learned basic Natural Language Processing concepts.
- Understood TF-IDF text vectorization.
- Implemented an SVM classification algorithm.
- Evaluated a machine learning classification model.
- Gained practical experience with Scikit-Learn.

## 📌 Project Information

- **Day:** 7
- **Task:** 2
- **Level:** Beginner
- **Domain:** Machine Learning / NLP
- **Algorithm:** Support Vector Machine (SVM)

---

**Developed as part of my Machine Learning learning journey.** 🚀
