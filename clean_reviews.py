import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemm = WordNetLemmatizer()

def clean_text_fast(text):
    # keep only alphabets
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    
    words = text.split()
    
    # remove stopwords first (faster)
    words = [w for w in words if w not in stop_words]

    # only lemmatize short lists (even faster)
    words = [lemm.lemmatize(w) for w in words]
    
    return " ".join(words)


# Load only required columns
df = pd.read_csv("Reviews.csv", usecols=['Text', 'Score'])


# Remove neutral
df = df[df['Score'] != 3]

# Create labels
df['sentiment'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)

print("Cleaning text...")

# Apply faster cleaning
from tqdm import tqdm
tqdm.pandas()

print("Cleaning reviews…")
df['cleaned_text'] = df['Text'].progress_apply(clean_text_fast)


print(df.head())
print("Cleaning completed!")
