from flask import Flask, request, jsonify, render_template
# Imports Flask framework and utilities:
# - Flask: core app framework
# - request: to access form data sent by user
# - jsonify: to send JSON responses (not used here but useful for APIs)
# - render_template: to render HTML templates

import pickle
# To load saved Python objects like ML models and vectorizers

import numpy as np
# Useful for numeric operations (here mostly standard practice, not strictly required)

# Load the trained model and vectorizer
model_path = 'sentiment_model.pkl'
vectorizer_path = 'vectorizer.pkl'

with open(model_path, 'rb') as model_file:
    model = pickle.load(model_file)
# Loads the pre-trained sentiment classification model from disk
# We need this so we can make predictions without retraining

with open(vectorizer_path, 'rb') as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)
# Loads the saved vectorizer (e.g., CountVectorizer or TfidfVectorizer)
# Needed to convert input text into the same numeric format used during training

app = Flask(__name__)
# Initializes the Flask web app
# __name__ ensures Flask knows where to look for templates and static files

@app.route('/')
def home():
    return render_template('index.html')
# Route for the home page (GET request)
# Renders index.html where the user can input text

@app.route('/predict', methods=['POST'])
def predict():
    # Extract text input from form
    text_input = [str(request.form['text'])]
    # Get the text entered by the user in the form
    # Wrap in a list because vectorizer expects iterable input

    # Transform input text using vectorizer
    transformed_text = vectorizer.transform(text_input)
    # Converts the raw text into numeric features compatible with the model

    # Make prediction
    prediction = model.predict(transformed_text)
    # Predicts sentiment (usually 0=Negative, 1=Positive)

    sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
    # Converts numeric prediction into a readable string

    return render_template('index.html', prediction_text=f'Sentiment: {sentiment}')
    # Renders the home page again, but now shows the prediction result

if __name__ == "__main__":
    app.run(debug=True)
# Starts the Flask development server
# debug=True allows automatic reload and shows detailed errors
