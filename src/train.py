import pandas as pd
import joblib
import json

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


# This is the file with our custom dataset
dataset_path = "data/fitness_goals_dataset.csv"

# This is the folder where we will save the trained model
model_folder = "models"

# This is the embedding model we use to turn text into numbers
embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"


# 1. Read the dataset
df = pd.read_csv(dataset_path)

texts = df["text"]
labels = df["label"]


# 2. Convert text labels into numbers
# Example: "weight_loss" becomes 5, "muscle_gain" becomes 3, etc.
label_encoder = LabelEncoder()
label_encoder.fit(labels)
number_labels = label_encoder.transform(labels)


# 3. Split the dataset into training data and test data
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    number_labels,
    test_size=0.2,
    random_state=42,
    stratify=number_labels  # Keeps the class distribution similar in the training and test sets
)


# 4. Load the embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer(embedding_model_name)


# 5. Turn text into embeddings
# The classifier cannot understand text directly.
# It needs numbers, so embeddings convert each sentence into a list of numbers.
print("Creating embeddings...")
train_embeddings = embedding_model.encode(train_texts.tolist())
test_embeddings = embedding_model.encode(test_texts.tolist())


# 6. Train the classifier
print("Training classifier...")
classifier = LogisticRegression(max_iter=1000)
classifier.fit(train_embeddings, train_labels)


# 7. Test the classifier
predictions = classifier.predict(test_embeddings)

accuracy = accuracy_score(test_labels, predictions)

print()
print("Accuracy:", round(accuracy, 3))
print()
print("Classification report:")
print(classification_report(
    test_labels,
    predictions,
    target_names=label_encoder.classes_,
    zero_division=0
))


# 8. Save the trained classifier
joblib.dump(classifier, "models/classifier.joblib")

# 9. Save the label encoder
joblib.dump(label_encoder, "models/label_encoder.joblib")


# 10. Save information about the model
metadata = {
    "embedding_model_name": embedding_model_name,
    "classifier": "Logistic Regression",
    "accuracy": accuracy,
    "labels": list(label_encoder.classes_)
}

with open("models/metadata.json", "w") as file:
    json.dump(metadata, file, indent=2)


print()
print("Model saved!")