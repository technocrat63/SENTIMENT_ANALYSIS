import pandas as pd

df = pd.read_csv("Reviews.csv")

# Keep only relevant columns
df = df[['Text', 'Score']]

# Remove neutral (Score = 3)
df = df[df['Score'] != 3]

# Create sentiment label
df['sentiment'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)

print(df.head())
print(df['sentiment'].value_counts())
