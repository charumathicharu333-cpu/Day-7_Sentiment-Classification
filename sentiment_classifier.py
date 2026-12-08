
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Step 1: Load dataset
df = pd.read_csv("sentiment.csv")

print("SENTIMENT DATASET")
print(df.head())

# Step 2: Separate reviews and labels
X = df["review"]
y = df["sentiment"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Step 4: Convert text into numerical features
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 5: Train SVM model
model = LinearSVC()
model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")

# Step 6: Make predictions
y_pred = model.predict(X_test_tfidf)

# Step 7: Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Step 8: Confusion matrix
cm = confusion_matrix(
    y_test, y_pred,
    labels=["negative", "positive"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues")
plt.title("Sentiment Classification - SVM")
plt.show()

# Step 9: Test new customer reviews
new_reviews = [
    "This product is amazing and excellent",
    "Very poor quality and waste of money",
    "I am happy with this purchase"
]

new_reviews_tfidf = vectorizer.transform(new_reviews)
predictions = model.predict(new_reviews_tfidf)

print("\nNEW REVIEW PREDICTIONS")
print("-------------------------")

for review, prediction in zip(new_reviews, predictions):
    print("\nReview:", review)
    print("Sentiment:", prediction.upper())
