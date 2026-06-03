from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample email dataset
emails = [
    "Win a free iPhone now",
    "Click here to claim your prize",
    "Your bank account needs verification",
    "Meeting scheduled for tomorrow",
    "Project report attached",
    "Team lunch at 1 PM"
]

labels = [
    "Phishing",
    "Phishing",
    "Phishing",
    "Safe",
    "Safe",
    "Safe"
]

# Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.3, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

# Predict a new email
new_email = ["Congratulations! You won a free gift card"]
new_email_vector = vectorizer.transform(new
