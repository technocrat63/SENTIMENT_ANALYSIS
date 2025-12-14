import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text_fast(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    # Fast version: stopwords only (no lemmatization)
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

print("Loading full dataset...")
df = pd.read_csv("Reviews.csv", usecols=['Text','Score'])

print("Preparing labels...")
df = df[df['Score'] != 3]
df['sentiment'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)

print("Cleaning full dataset... (will take time)")
from tqdm import tqdm
tqdm.pandas()

df['cleaned_text'] = df['Text'].progress_apply(clean_text_fast)


print("Extracting TF-IDF features...")
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['cleaned_text'])
y = df['sentiment']

print("Training model...")
model = LogisticRegression(max_iter=200)
model.fit(X, y)

print("Saving model & vectorizer...")
pickle.dump(model, open("sentiment_model_full.pkl", "wb"))
pickle.dump(tfidf, open("tfidf_full.pkl", "wb"))

print("Training complete!")
