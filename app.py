import json

import gradio as gr
import joblib
from sentence_transformers import SentenceTransformer


# Load information about the model
with open("models/metadata.json", "r") as file:
    metadata = json.load(file)


# Load the same embedding model we used during training
embedding_model = SentenceTransformer(metadata["embedding_model_name"])

# Load the trained classifier
classifier = joblib.load("models/classifier.joblib")

# Load the label encoder
label_encoder = joblib.load("models/label_encoder.joblib")


# Simple explanations for each class
label_explanations = {
    "weight_loss": "The user wants to lose weight or reduce body fat.",
    "muscle_gain": "The user wants to build muscle or gain size.",
    "strength": "The user wants to lift heavier or become stronger.",
    "endurance": "The user wants better stamina or cardio fitness.",
    "flexibility": "The user wants better mobility or flexibility.",
    "general_health": "The user wants general health, wellness, or a more active lifestyle."
}


def predict_goal(user_text):
    # Check if the input is empty
    if user_text.strip() == "":
        return "Please enter a fitness goal."

    # Convert the user's text into an embedding
    user_embedding = embedding_model.encode([user_text])

    # Predict the class number
    predicted_number = classifier.predict(user_embedding)[0]

    # Convert the class number back into a class name
    predicted_label = label_encoder.inverse_transform([predicted_number])[0]

    # Get a short explanation for the predicted class
    explanation = label_explanations[predicted_label]

    return f"Prediction: {predicted_label}\n\nExplanation: {explanation}"


demo = gr.Interface(
    fn=predict_goal,
    inputs=gr.Textbox(
        label="Write your fitness goal",
        placeholder="Example: I want to build bigger glutes and legs.",
        lines=3
    ),
    outputs=gr.Textbox(label="Model prediction"),
    title="Fitness Goal Classifier",
    description=(
        "This demo uses sentence embeddings and a Logistic Regression classifier "
        "to classify fitness goals into six categories."
    ),
    examples=[
        ["I want to lose belly fat."],
        ["I want to build bigger legs and glutes."],
        ["I want to lift heavier weights."],
        ["I want to run longer without getting tired."],
        ["I want to become more flexible."],
        ["I want to be healthier and more active."]
    ]
)


demo.launch()