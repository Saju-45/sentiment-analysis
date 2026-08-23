# sentiment-analysis


## Overview
This mini-project performs sentiment analysis on text data (e.g., customer product reviews) to automatically classify statements into **Positive**, **Negative**, or **Neutral** sentiments using Natural Language Processing (NLP) techniques.

## Features & Methods Used
* **VADER Lexicon**: Utilizes NLTK's `SentimentIntensityAnalyzer` (Valence Aware Dictionary and sEntiment Reasoner), specifically tuned for sentiment expressed in social media and product review contexts.
* **Data Processing**: Pandas dataframe structures for efficient text processing.
* **Visualization**: Seaborn and Matplotlib to plot customer sentiment distribution.

## Results & Visualization
The script analyzes input text, computes a normalized compound polarity score, and outputs the overall sentiment distribution:

![Sentiment Distribution](sentiment_distribution.png)

## Business Applications
* **Product Development**: Quickly identify recurring negative feedback to fix hardware or software defects.
* **Marketing Strategy**: Highlight features praised in positive reviews within upcoming ad campaigns.
* **Customer Support**: Prioritize urgent negative feedback for immediate resolution.

## How to Run
1. Clone the repository.
2. Activate your virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
