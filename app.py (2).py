import pickle
import nltk
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Initialize Flask App
app = Flask(__name__)

# Download NLTK resources (minimal download for prediction)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Initialize NLP tools (must match training)
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_input(text):
    """Same preprocessing as training script"""
    text = text.lower()
    tokens = word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(token) for token in tokens 
                      if token.isalpha() and token not in stop_words]
    return " ".join(cleaned_tokens)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get raw text from form
        raw_text = request.form.get('medical_text')
        
        if not raw_text:
            return render_template('index.html', error="Please enter some text.")
        
        # Preprocess the text
        processed_text = preprocess_input(raw_text)
        
        # Predict
        prediction = model.predict([processed_text])[0]
        
        # Get Confidence Score (Probability)
        probabilities = model.predict_proba([processed_text])[0]
        confidence = max(probabilities) * 100
        
        return render_template('result.html', 
                               original_text=raw_text, 
                               prediction=prediction, 
                               confidence=f"{confidence:.2f}")

if __name__ == "__main__":
    app.run(debug=True)