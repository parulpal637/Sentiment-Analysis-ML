reviews = [
    "I love this product",
    "This is bad",
    "Amazing experience",
    "Worst service",
    "It is okay"
]

labels = [
    "Positive",
    "Negative",
    "Positive",
    "Negative",
    "Neutral"
]
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(reviews)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X, labels)
new_review = ["I hate this product"]  # Tum apna test sentence likh sakte ho

new_X = vectorizer.transform(new_review)
result = model.predict(new_X)

print("Sentiment:", result[0])
