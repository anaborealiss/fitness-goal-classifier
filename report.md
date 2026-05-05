# Fitness Goal Classification Using Sentence Embeddings

## Introduction

This project is about text classification in the fitness and wellness domain. The goal is to classify short user messages into one main fitness goal category.

The problem is that people describe similar fitness goals in different ways. For example, "I want to lose weight", "I want to slim down", and "I want to reduce body fat" have similar meaning, but the wording is different. Sentence embeddings help represent these messages as numerical vectors that capture meaning.

## Method

I created a custom dataset with 100 short fitness goal messages. Each example has a text and a label.

The labels are:

- weight_loss
- muscle_gain
- strength
- endurance
- flexibility
- general_health

The project uses the pre-trained embedding model `sentence-transformers/all-MiniLM-L6-v2`. This model converts each text into a sentence embedding.

A Logistic Regression classifier was trained on these embeddings. The dataset was split into training and test data. The model reached an accuracy of 0.85 on the test set.

## Deployment Links

GitHub repository: https://github.com/anaborealiss/fitness-goal-classifier

Hugging Face dataset: https://huggingface.co/datasets/anaborealiss/fitness-goal-dataset

Hugging Face demo: https://huggingface.co/spaces/anaborealiss/fitness-goal-classifier

## Reflection on Using AI

I used AI tools to help plan the project, write code, understand the code, and write documentation.

It was very helpful and efficient to use AI, especially for creating the first version of the custom dataset quickly. However, coding is like handwriting. Everyone has their own style, even AI. Because of this, I spent time analysing the code I received and restructuring it in a way that was clear and understandable for me.

AI helped me work faster, but I still needed to test the code and check the results.

## Limitations and Future Work

The current model is a single-label classifier. It predicts only one main fitness goal for each message. If a user writes several goals in one message, the model still chooses only one label.

The dataset is also small, so the model may not work perfectly on all real fitness messages. In the future, the dataset could be expanded, and several classifiers could be trained and compared.