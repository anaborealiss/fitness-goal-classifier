# Fitness Goal Classifier

A simple machine learning demo that classifies short fitness goal messages.

The user writes a fitness goal, and the model predicts one main category.

Example:

Input: I wanna get stronger

Output: strength

## What This Project Does

This project uses sentence embeddings and a Logistic Regression classifier.

The process is:

text -> sentence embedding -> classifier -> predicted label

The model can predict these labels:

- weight_loss
- muscle_gain
- strength
- endurance
- flexibility
- general_health

## Files

- data/fitness_goals_dataset.csv  
  Custom dataset with 100 fitness goal examples.

- src/create_dataset.py  
  Creates the dataset file.

- src/train.py  
  Trains the classifier and saves the model.

- models/classifier.joblib  
  The trained classifier.

- models/label_encoder.joblib  
  Converts predicted numbers back into label names.

- models/metadata.json  
  Stores basic model information.

- app.py  
  Gradio web demo.

- requirements.txt  
  Python libraries needed to run the project.

- report.md  
  Short assignment report.

## Dataset

The dataset has two columns:

- text
- label

Example:

| text | label |
|---|---|
| I want to lose weight. | weight_loss |
| I want to build muscle. | muscle_gain |
| I want to run longer. | endurance |

## Model

Embedding model:

sentence-transformers/all-MiniLM-L6-v2

Classifier:

Logistic Regression

Test accuracy:

0.85

## How to Run Locally

Create a virtual environment:

python3 -m venv .venv

Activate it:

source .venv/bin/activate

Install libraries:

pip install -r requirements.txt

Create the dataset:

python src/create_dataset.py

Train the model:

python src/train.py

Run the demo:

python app.py

Then open the local Gradio link in your browser.

## Hugging Face Links

Hugging Face dataset: https://huggingface.co/datasets/anaborealiss/fitness-goal-dataset

Hugging Face demo: https://huggingface.co/spaces/anaborealiss/fitness-goal-classifier

## Notes

This is a single-label classifier. It predicts only one main fitness goal.

If a message contains two goals, for example weight loss and muscle gain, the model still returns only one label.