import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
df = pd.read_csv("data/Womens Clothing E-Commerce Reviews.csv")

# Remove missing reviews
df = df.dropna(subset=["Review Text"])


# Create sentiment labels
def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"


df["Sentiment"] = df["Rating"].apply(get_sentiment)

print(df[["Rating", "Sentiment"]].head(15))

print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

print("\nSample Reviews:\n")

for review in df["Review Text"].head(5):
    print(review)
    print("-" * 50)

def clean_text(text):
    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = text.strip()

    return text

df["Clean_Review"] = df["Review Text"].apply(clean_text)

print("\nOriginal vs Cleaned Reviews:\n")

for i in range(5):
    print("Original:")
    print(df["Review Text"].iloc[i])

    print("\nCleaned:")
    print(df["Clean_Review"].iloc[i])

    print("\n" + "=" * 80 + "\n")

X = df["Clean_Review"]

y = df["Sentiment"]

print("\nFirst 5 Inputs:")
print(X.head())

print("\nFirst 5 Outputs:")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("\nTraining Matrix Shape:")
print(X_train_vectorized.shape)

print("\nTesting Matrix Shape:")
print(X_test_vectorized.shape)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectorized, y_train)
y_pred = model.predict(X_test_vectorized)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully.")