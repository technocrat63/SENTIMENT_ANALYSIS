import pickle
from A_preprocess import clean_text

model = pickle.load(open("sentiment_model_full.pkl", "rb"))
tfidf = pickle.load(open("tfidf_full.pkl", "rb"))

review = input("Enter a review: ")

cleaned = clean_text(review)
vector = tfidf.transform([cleaned])

prediction = model.predict(vector)

if prediction[0] == 1:
    print("Sentiment: POSITIVE 😊")
else:
    print("Sentiment: NEGATIVE 😡")
    
