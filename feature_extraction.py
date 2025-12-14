import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned data (from previous step)
df = pd.read_csv("Reviews.csv", usecols=['Text', 'Score']).sample(500, random_state=42)
df = df[df['Score'] != 3]
df['sentiment'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)

# Load cleaning function
from A_preprocess import clean_text
from tqdm import tqdm
tqdm.pandas()

print("Cleaning text for TF-IDF…")
df['cleaned_text'] = df['Text'].progress_apply(clean_text)


# TF-IDF vectorization
tfidf = TfidfVectorizer(max_features=5000)   # 5000 best words

X = tfidf.fit_transform(df['cleaned_text'])   # features
y = df['sentiment']                           # labels

print("TF-IDF Shape:", X.shape)
print("Example vector:", X[0])
