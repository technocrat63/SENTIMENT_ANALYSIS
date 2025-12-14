import pickle
import matplotlib.pyplot as plt
from A_preprocess import clean_text

# Load trained model and TF-IDF
model = pickle.load(open("sentiment_model_full.pkl", "rb"))
tfidf = pickle.load(open("tfidf_full.pkl", "rb"))

reviews = []
cleaned_reviews = []
predictions = []

print("Enter your reviews one by one.")
print("Type 'DONE' when finished.\n")

# ---------- INPUT LOOP ----------
while True:
    review = input("Enter review: ")

    if review.upper() == "DONE":
        break

    reviews.append(review)

    # Clean review
    cleaned = clean_text(review)
    cleaned_reviews.append(cleaned)

    # Feature extraction
    vector = tfidf.transform([cleaned])

    # Prediction with probability
    prob = model.predict_proba(vector)[0][1]  # probability of positive

    # Decide sentiment
    if prob >= 0.55:
        sentiment = "Positive"
    elif prob <= 0.45:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    predictions.append(sentiment)

    print(f"Cleaned Review   : {cleaned}")
    print(f"TF-IDF Shape     : {vector.shape}")
    print(f"Predicted Sentiment: {sentiment}\n")

# ---------- COUNT RESULTS ----------
positive = predictions.count("Positive")
negative = predictions.count("Negative")
neutral  = predictions.count("Neutral")

total = len(predictions)

# Avoid division by zero
if total == 0:
    print("No reviews entered.")
    exit()

pos_pct = (positive / total) * 100
neg_pct = (negative / total) * 100
neu_pct = (neutral / total) * 100

# ---------- FINAL SUMMARY ----------
print("\n===== FINAL SUMMARY =====")
print(f"Total Reviews   : {total}")
print(f"Positive Reviews: {positive} ({pos_pct:.2f}%)")
print(f"Negative Reviews: {negative} ({neg_pct:.2f}%)")
print(f"Neutral Reviews : {neutral} ({neu_pct:.2f}%)")

# ---------- PIE CHART ----------
labels = [
    f"Positive ({pos_pct:.2f}%) 😊",
    f"Negative ({neg_pct:.2f}%) 😡",
    f"Neutral ({neu_pct:.2f}%) 😐"
]

sizes = [pos_pct, neg_pct, neu_pct]

plt.figure()
plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
plt.title("Sentiment Distribution (Manual Reviews)")
plt.axis("equal")

plt.show()
