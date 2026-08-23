import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download VADER lexicon for sentiment analysis
nltk.download('vader_lexicon')

# Initialize VADER analyzer
sia = SentimentIntensityAnalyzer()

# Sample dataset (simulating Amazon product reviews)
data = {
    'Review_ID': [1, 2, 3, 4, 5, 6],
    'Text': [
        "This product is amazing! Excellent build quality and fast shipping.",
        "Worst purchase ever. Broke after two days of use.",
        "It's decent, does the job. Nothing special.",
        "I absolutely love it, works like a charm!",
        "Terrible customer service and slow delivery.",
        "Average quality. Neither good nor bad."
    ]
}

df = pd.DataFrame(data)

# Function to classify sentiment and compound score
def get_sentiment(text):
    scores = sia.polarity_scores(text)
    compound = scores['compound']
    
    if compound >= 0.05:
        sentiment = 'Positive'
    elif compound <= -0.05:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
        
    return pd.Series([compound, sentiment])

# Apply sentiment analysis
df[['Compound_Score', 'Sentiment']] = df['Text'].apply(get_sentiment)

# Display analysis
print("\n--- Sentiment Results ---")
print(df[['Text', 'Compound_Score', 'Sentiment']])

# Summary Insights (Public Opinion Patterns)
print("\n--- Sentiment Distribution ---")
print(df['Sentiment'].value_counts())

# Plot results
sns.countplot(x='Sentiment', data=df, palette='Set2')
plt.title('Customer Review Sentiment Analysis')
plt.xlabel('Sentiment Class')
plt.ylabel('Count')
plt.savefig('sentiment_distribution.png')
plt.show()