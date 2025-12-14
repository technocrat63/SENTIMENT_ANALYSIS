import pandas as pd
import matplotlib.pyplot as plt

# Load dataset (only Score column is enough)
df = pd.read_csv("Reviews.csv", usecols=["Score"])

# Total reviews
total_reviews = len(df)

# Count sentiments
positive = len(df[df["Score"] > 3])   # 4,5
negative = len(df[df["Score"] < 3])   # 1,2
neutral  = len(df[df["Score"] == 3])  # 3

# Calculate percentages
positive_pct = (positive / total_reviews) * 100
negative_pct = (negative / total_reviews) * 100
neutral_pct  = (neutral  / total_reviews) * 100

# Print results in terminal
print("Sentiment Distribution:")
print(f"Positive Reviews : {positive} ({positive_pct:.2f}%)")
print(f"Negative Reviews : {negative} ({negative_pct:.2f}%)")
print(f"Neutral Reviews  : {neutral} ({neutral_pct:.2f}%)")

# Data for pie chart
labels = [
    f"Positive ({positive_pct:.2f}%) 😊",
    f"Negative ({negative_pct:.2f}%) 😡",
    f"Neutral ({neutral_pct:.2f}%) 😐"
]

sizes = [positive_pct, negative_pct, neutral_pct]

# Plot circular pie chart
plt.figure()
plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
plt.title("Sentiment Distribution of Amazon Product Reviews")
plt.axis("equal")  # Makes pie chart circular

plt.show()
