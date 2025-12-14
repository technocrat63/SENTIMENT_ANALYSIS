import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

lemm = WordNetLemmatizer()

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text) 
    text = text.lower() 
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    words = [lemm.lemmatize(w) for w in words]
    return " ".join(words)

sample = "This product is AMAZING!!! Works perfectly, I loved it 😍😍"
print(clean_text(sample))
