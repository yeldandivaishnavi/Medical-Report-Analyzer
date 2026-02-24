import pandas as pd
import nltk
import pickle
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

# Initialize NLP tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Preprocesses text: Lowercase -> Tokenize -> Remove Stopwords -> Lemmatize
    """
    # 1. Lowercase
    text = text.lower()
    # 2. Tokenize
    tokens = word_tokenize(text)
    # 3. Remove stopwords and non-alphabetic tokens, then Lemmatize
    cleaned_tokens = [lemmatizer.lemmatize(token) for token in tokens 
                      if token.isalpha() and token not in stop_words]
    # 4. Join back to string
    return " ".join(cleaned_tokens)

def train_and_save():
    print("Loading dataset...")
    # Load dataset
    df = pd.read_csv('dataset.csv')
    
    # Handle missing values
    df = df.dropna()

    print("Preprocessing text...")
    # Apply preprocessing
    df['processed_text'] = df['text'].apply(preprocess_text)

    # Features and Labels
    X = df['processed_text']
    y = df['category']

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Building ML Pipeline...")
    # Create a Pipeline: TF-IDF Vectorizer -> Logistic Regression
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000)),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])

    print("Training model...")
    model_pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = model_pipeline.predict(X_test)
    print("="*50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("="*50)

    # Save Model
    with open('model.pkl', 'wb') as f:
        pickle.dump(model_pipeline, f)
    
    print("Model trained and saved as model.pkl")

if __name__ == "__main__":
    train_and_save()