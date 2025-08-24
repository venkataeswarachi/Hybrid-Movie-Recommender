#!/usr/bin/env python
# coding: utf-8

# ## Content-based Recommender

# In[1]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


from scipy import sparse
import ast
from sklearn.metrics.pairwise import cosine_similarity
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pickle
import warnings
warnings.filterwarnings('ignore')


# In[2]:


df_main = pd.read_csv('../data/content.csv')
df_main.head()


# In[3]:


df_main.shape


# In[4]:


df_main.dtypes


# In[5]:


df_main.isnull().sum()


# In[6]:


df_main.describe()


# From 9541 movies, 2301 movies do not have a tagline. The nulls in this column have been impiuted by blank string. The same has been done for other columns like overview, keywords, cast and director.  

# In[7]:


#Converting datatype from float to integer 
df_main['tmdb_votes'] = df_main['tmdb_votes'].map(int)


# In[8]:


#Converting datatype from float to integer 
df_main['imdb_votes'] = df_main['imdb_votes'].map(int)


# In[9]:


df_main['overview'].fillna('', inplace=True)


# In[10]:


df_main['tagline'].fillna('', inplace=True)


# In[11]:


df_main['keywords'].fillna('', inplace=True)


# In[12]:


df_main['cast'].fillna('', inplace=True)


# In[13]:


df_main['director'].fillna('', inplace=True)


# In[14]:


df_main['body'] = df_main['overview'] + ' ' + df_main['tagline']


# In[15]:


df_main['body'] = df_main['body'].str.lower()


# In[16]:


lemmatizer = WordNetLemmatizer()


# In[17]:


#Check lemmatizer
lemmatizer.lemmatize('siblings')


# In[18]:


#Remove stopwords and clean text
def remove_stop(row):
    clean_row = ''
    for word in row.split():
        if word not in set(stopwords.words('english')):
            #Before stemming a word, match a single character 
            #not present in the list below and replace it
            word = lemmatizer.lemmatize(re.sub('[^a-zA-Z0-9]','', word))
            if len(word)>0:
                clean_row += word + ' '
    return clean_row


# In[19]:


#Remove stop words from the body column
df_main['body'] = df_main['body'].map(remove_stop)


# In[20]:


#Delete overview and tagline columns
df_main.drop(columns=['overview', 'tagline'], inplace=True)


# Used a TF-IDF Vectorizer to vectorize text in movie tagline and synopsis.

# In[21]:


tfidf = TfidfVectorizer(min_df=0, max_df=.9)
tfidf_matrix = tfidf.fit_transform(df_main['body'])


# In[22]:


#Calculate similarity score
similarity_plot = cosine_similarity(sparse.csr_matrix(tfidf_matrix))


# Make recommendations for movie `Godfather`.

# In[23]:


movie_name = 'Godfather'
index = df_main[df_main['title'].str.contains(movie_name)].index[0]
result = df_main.loc[[val for val in np.argsort(similarity_plot[index])[::-1][1:10]]]
result


# This basic recommender filters movies based on `tagline` and `overview` of the movie. `Godfather` is a crime & drama movie. The recommender filtered *mafia* movies but also suggested `Made` & `Johnny Dangerously`. Johnny Dangerouslly is a comedy mafia movie but Made is not related. More features must be considered to enhance the recommender. 

# ### Additional Movie Features

# This section is dedicated to addidng features like `keywords`, `director` and `cast`.

# In[24]:


df_main['body'] = df_main['body'] + ' ' + df_main['keywords']


# Use the `remove_stop` function created before to remove English stop words, lowercase and lemmatize the text. 

# In[25]:


df_main['body'] = df_main['body'].map(remove_stop)


# Since the contents of column `keywords` have been cleaned and combined in the `body` column, it can be deleted from the dataframe. 

# In[26]:


df_main.drop(columns=['keywords'], inplace=True)


# Vectorizing `overview`, `tagline` and `keywords` combines in the column `body`.

# In[27]:


tfidf = TfidfVectorizer(min_df=1, max_df = 0.9)
tfidf_matrix = tfidf.fit_transform(df_main['body'])
#Calculate cosine similarity 
similarity_keywords = cosine_similarity(sparse.csr_matrix(tfidf_matrix))


# In[28]:


movie_name = 'Godfather'
index = df_main[df_main['title'].str.contains(movie_name)].index[0]
result = df_main.loc[[val for val in np.argsort(similarity_keywords[index])[::-1][1:10]]]
result


# An important feature considered by user while choosing a movie is the `director` and `cast`. 

# In[29]:


df_main['body'] = df_main['body'] + ' ' + df_main['director'] + ' ' + df_main['cast']


# In[30]:


df_main.drop(columns=['director', 'cast'], inplace=True)


# In[31]:


df_main.head()


# The next feature that plays an important role in a user's movie selection is the movie `genre`.

# In[32]:


df_main['genres_text'] = df_main['genres'].map(lambda x: (' '.join(x.split('|'))).lower())


# In[33]:


df_main['body'] = df_main['body'] + ' ' + df_main['genres_text']


# In[34]:


df_main.drop(columns=['genres_text'], inplace=True)


# In[35]:


df_main.head()


# In[36]:


df_main.shape


# Vectorize `overview`, `tagline`, `keywords`, `director`, `cast` and `genre` all combined in the `body` column using TF-IDF. 

# In[37]:


tfidf = TfidfVectorizer(min_df=1, max_df = .85)
tfidf_matrix = tfidf.fit_transform(df_main['body'])
similarity_cast = cosine_similarity(sparse.csc_matrix(tfidf_matrix))


# In[38]:


similarity_cast.shape


# In[39]:


movie_name = 'Godfather'
index = df_main[df_main['title'].str.contains(movie_name)].index[0]
result = df_main.loc[[val for val in np.argsort(similarity_cast[index])[::-1][1:10]]]
result


# The above recommedations are more in similar to the movie `Godfather` than any of the recommendations obtained before. The following code adds the feature of polarity score to the recommender. 

# ### Sentiment Analysis

# In[40]:


sia = SentimentIntensityAnalyzer()


# In[41]:


sia.polarity_scores(df_main['body'].values[0])


# Compound polarity score has been used in the recommender. 

# In[42]:


df_main['sentiment_score'] = df_main['body'].map(lambda x: sia.polarity_scores(x)['compound'])


# In[43]:


plt.figure(figsize=(8,6))
sns.displot(df_main['sentiment_score'], bins=50, color='#582f9a')
plt.xlabel('Polarity Score')
plt.ylabel('Count')
plt.title('Sentiment Analysis of Movie Content')
plt.savefig('../images/sentiment_analysis', facecolor='w', transparent=False, dpi = 1000, bbox_inches='tight');


# Vectorizing the `body` column of the dataframe and combining sentiment analysis scores column and vetorized columns to calculate cosine similarity between the movies.  

# In[44]:


tfidf = TfidfVectorizer(min_df=1, max_df = .85)
tfidf_df = pd.DataFrame(tfidf.fit_transform(df_main['body']).todense(),
             columns=tfidf.get_feature_names())


# In[45]:


#Combine vectorized columns with sentiment analysis column
df_vect = pd.concat([tfidf_df, 0.2 * df_main['sentiment_score']], axis=1)


# The vectorized matrix was turned into a dense matrix for concatenation. It has been converted back to sparse matrix to calculate similarity. 

# In[46]:


similarity = cosine_similarity(sparse.csr_matrix(df_vect))


# In[47]:


movie_name = 'Godfather'
index = df_main[df_main['title'].str.contains(movie_name)].index[0]
result = df_main.loc[[val for val in np.argsort(similarity[index])[::-1][1:11]]]
result


# In[48]:


movie_name = 'Casablanca'
index = df_main[df_main['title'].str.contains(movie_name)].index[0]
result = df_main.loc[[val for val in np.argsort(similarity[index])[::-1][1:11]]]
result


# The content-based recommender works well and makes relevant recommendations. It has recommended drama/crime/mafia movies for Godfather and romance/drama/war movies for Casablanca.

# The `similarity` matrix is a relevance matrix that contains all the movies from the dataset used. 

# In[49]:


#Save the similarity matrix as a pickle
pickle.dump(similarity, open('../data/movie_similarity_matrix.pkl', 'wb'))


# Now that we have built a recommendation system that recommends movies based on a movie's content, the next step would be to implement this for a user based on the user's activity or viewing history.

# In[50]:


#Converting the similarity matrix into a dataframe.
df_content_sim = pd.DataFrame(similarity, index=df_main['title'].values, columns=df_main['title'].values)


# In[51]:


df_content_sim.drop_duplicates(inplace=True)


# In[52]:


#Import user database
df_user = pd.read_csv('../data/ratings_title.csv')
df_user


# As seen below, there are users that have rated 20 movies on one side of the spectrum and 2698 movies on the other side of the spectrum. In order to make it easier to evaluate whether the recommendations make sense, user with 20 movie ratings as been chosen. 

# In[53]:


df_user.groupby('userId')['movieId'].count().sort_values()


# In[54]:


#Movies watched by user 569
df_user[df_user['userId'] == 569]


# The following code takes into account the movies that the user has seen, computes movies related to these movies, ranks them based on relevancy score and recommends them. 

# In[55]:


user = 569
def get_content_similarity(user):

    #Current/target user
    df_current_user = df_user[df_user['userId'] == user]

    #Extract movies watched by target user
    user_watched_movies = df_current_user['title'].values

    #target user's mean rating
    user_mean_rating = df_current_user['rating'].mean()

    #Filter the list of movies by like/dislike based on user's rating
    user_movies = []
    for movie in user_watched_movies:
        if df_current_user[df_current_user['title'] == movie]['rating'].values >= user_mean_rating:
            user_movies.append(movie)

    #Create an empty dataframe to store movie recommendations for each movie seen by the user
    similar_movies = pd.DataFrame()
    #Loop through the movies watched by the user
    for movie in user_movies:
        #The drop statement avoids recommending movies already watched by the user
        similar_movies = similar_movies.append(df_content_sim[movie].drop(user_movies))
    return similar_movies.sum().sort_values(ascending = False)


# In[56]:


get_content_similarity(user)[0:11]


# The movies watched by user `569` fall under a mixed bag of genres.  There are movies from Drama, Crime, Thriller to Children category. Most of the recommendations are movies from franchise like Jurrasic World, Die Hard and Batman. It is obvious to get franchise recommendations due to high similarity scores between their contents. But often times sequels of movies are not as popular as the original ones, and the algorithm does not consider popularity. Overall, the recommender has filtered movies that fall under sci-fi, action, crime and thriller. But the algorithm has not caught comedy or romance. In short, the recommendations are less diverse. 

# ### Inferences
# 
# This recommendation engine focuses on content of the movies. It considers features like genre, movie synopsis, tagline, keywords, director and cast; and determines the similarity between movies based on these features. This recommender does not need any data from other users and hence can be easily scaled to large number of users. This is mainly bacause the item data (movies) does not grow as rapidly as user data. It is also helpful in recommending niche/less popular items specific to the user's interest. This recommender also solves the problem of cold start for new users, as it is not affected by inadequate ratings data. 
# 
# While this model has its advantages, it also suffers from a fair share of disadvantages. It relies predominantly on domain knowledge as most of the features are engineered manually. Therefore the model can only be as good as its features. Additionally, it makes recommendations based on the user's existing interests. It is therefore less diverse in regards to recommending new items. It has a limited ability towards expansion. Another disadvantage of this model is that it does not consider the popularity of the recommendations. 

# In[ ]:




