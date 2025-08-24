import pandas as pd
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
df_main = pd.read_csv('data/content.csv')

print("Data shape:", df_main.shape)

# Fill missing values
df_main['overview'].fillna('', inplace=True)
df_main['tagline'].fillna('', inplace=True)
df_main['keywords'].fillna('', inplace=True)
df_main['cast'].fillna('', inplace=True)
df_main['director'].fillna('', inplace=True)

# Convert vote counts to int
df_main['tmdb_votes'] = df_main['tmdb_votes'].map(int)
df_main['imdb_votes'] = df_main['imdb_votes'].map(int)

print("Processing text data...")
# Combine overview and tagline
df_main['body'] = df_main['overview'] + ' ' + df_main['tagline']
df_main['body'] = df_main['body'].str.lower()

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# Remove stopwords and clean text
def remove_stop(row):
    clean_row = ''
    for word in row.split():
        if word not in set(stopwords.words('english')):
            word = lemmatizer.lemmatize(re.sub('[^a-zA-Z0-9]','', word))
            if len(word)>0:
                clean_row += word + ' '
    return clean_row

# Clean the body text
df_main['body'] = df_main['body'].map(remove_stop)

# Add keywords
df_main['body'] = df_main['body'] + ' ' + df_main['keywords']
df_main['body'] = df_main['body'].map(remove_stop)

# Add director and cast
df_main['body'] = df_main['body'] + ' ' + df_main['director'] + ' ' + df_main['cast']

# Add genres
df_main['genres_text'] = df_main['genres'].map(lambda x: (' '.join(x.split('|'))).lower())
df_main['body'] = df_main['body'] + ' ' + df_main['genres_text']

print("Performing sentiment analysis...")
# Sentiment analysis
sia = SentimentIntensityAnalyzer()
df_main['sentiment_score'] = df_main['body'].map(lambda x: sia.polarity_scores(x)['compound'])

print("Vectorizing text...")
# TF-IDF vectorization
tfidf = TfidfVectorizer(min_df=1, max_df = .85)
tfidf_df = pd.DataFrame(tfidf.fit_transform(df_main['body']).todense(),
             columns=tfidf.get_feature_names())

# Combine vectorized columns with sentiment analysis
df_vect = pd.concat([tfidf_df, 0.2 * df_main['sentiment_score']], axis=1)

print("Calculating similarity matrix...")
# Calculate similarity
similarity = cosine_similarity(sparse.csr_matrix(df_vect))

print("Saving similarity matrix...")
# Save the similarity matrix
pickle.dump(similarity, open('data/movie_similarity_matrix.pkl', 'wb'))

# Also save to recommender_app directory
pickle.dump(similarity, open('recommender_app/movie_similarity_matrix.pkl', 'wb'))

print("Similarity matrix saved successfully!")
print("Matrix shape:", similarity.shape) 