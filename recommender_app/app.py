import streamlit as st
import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
import os
import sys

# Add the current directory to the path to import functions
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from functions import *

# Page configuration
st.set_page_config(
    page_title="🎬 Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .movie-card {
        background-color: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border-left: 4px solid #28a745;
    }
    .rating-slider {
        margin: 1rem 0;
    }
    .recommendation-table {
        background-color: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

def load_data():
    """Load all required data files"""
    try:
        # Load data
        df_content = pd.read_csv('clean_content.csv')
        df_user = pd.read_csv('ratings_title.csv')
        df_user.rename(columns={'userId':'user_id', 'movieId':'movie_id'}, inplace=True)
        
        # Load similarity matrix
        if os.path.exists('movie_similarity_matrix.pkl'):
            content_similarity = pickle.load(open('movie_similarity_matrix.pkl', 'rb'))
            df_content_sim = pd.DataFrame(content_similarity, 
                                        index=df_content['title'].values, 
                                        columns=df_content['title'].values)
            return df_content, df_user, df_content_sim, True
        else:
            st.error("❌ Similarity matrix not found! Please run the setup script first.")
            return df_content, df_user, None, False
            
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        return None, None, None, False

def get_content_similar_movies(user, df_user, df_content, df_content_sim):
    """Get content-based movie recommendations"""
    try:
        # Current/target user
        df_current_user = df_user[df_user['user_id'] == user]
        
        # Movies watched by the current/target user
        user_watched_movies = df_current_user['title'].values
        
        # User's mean rating
        user_mean_rating = df_current_user['rating'].mean()
        
        # Filter the list of movies by like/dislike based on user's rating
        user_movies = []
        for movie in user_watched_movies:
            if df_current_user[df_current_user['title'] == movie]['rating'].values >= user_mean_rating:
                user_movies.append(movie)
                
        # Create an empty dataframe to store movie recommendations
        similar_movies = pd.DataFrame()
        
        # Loop through each movie seen by the user
        for movie in user_movies:
            # Add similarity score for each movie with user_movie
            # Remove movies that the user has already seen
            similar_movies = pd.concat([similar_movies, df_content_sim[movie].drop(user_watched_movies)], axis=0)
            
        # Add the similarity score of each movie and select the movies with high scores
        content_rec = pd.DataFrame(similar_movies.sum()).reset_index().rename(columns={'index': 'title',
                        0: 'content_similarity'})
        return pd.merge(df_content[['title', 'genres']], content_rec, how='inner').sort_values(by='content_similarity', ascending=False)
    except Exception as e:
        st.error(f"Error in content-based filtering: {str(e)}")
        return pd.DataFrame()

def get_user_similar_movies(user, similarity_threshold, df_user, df_content, norm_user_item, df_user_sim):
    """Get collaborative filtering movie recommendations"""
    try:
        # Extract similar users and their similarity score with the target user
        similar_users = df_user_sim[df_user_sim[user] > similarity_threshold][user].sort_values(ascending=False)[1:]
        
        # Extract movies watched by the target user
        target_user_movies = norm_user_item.loc[norm_user_item.index == user].dropna(axis=1, how='all')
        
        # Extract movies watched by similar users
        similar_user_movies = norm_user_item[norm_user_item.index.isin(similar_users.index)].dropna(axis=1, how='all')
        
        # Keep the movies watched by similar users but not by the target user
        for column in target_user_movies.columns:
            if column in similar_user_movies.columns:
                similar_user_movies = similar_user_movies.drop(column, axis=1)
                
        # Weighted average
        movie_score = {}
        # Loop through the movies seen by similar users
        for movie in similar_user_movies.columns:
            # Extract the rating for each movie
            movie_rating = similar_user_movies[movie]
            # Variables to calculate weighted average
            numerator = 0
            denominator = 0
            # Loop through the similar users for that movie
            for user_id in similar_users.index:
                # If the similar user has seen the movie
                if pd.notnull(movie_rating[user_id]):
                    # Weighted score is the product of user similarity score and movie rating
                    weighted_score = similar_users[user_id] * movie_rating[user_id]
                    numerator += weighted_score
                    denominator += similar_users[user_id]
            if denominator > 0:
                movie_score[movie] = numerator / denominator
                
        # Save the movie and the similarity score in a dataframe
        movie_score = pd.DataFrame(movie_score.items(), columns=['title', 'user_similarity'])
        user_rec = pd.merge(df_content[['title','genres','year']], movie_score[['title', 'user_similarity']], how='inner')
        return user_rec.sort_values(by=['user_similarity', 'year'], ascending=False)
    except Exception as e:
        st.error(f"Error in collaborative filtering: {str(e)}")
        return pd.DataFrame()

def hybrid_recommender(user, df_user, df_content, df_content_sim):
    """Get hybrid movie recommendations"""
    try:
        # Create User-Item Matrix
        user_item = df_user.pivot_table(values='rating', index='user_id', columns='title')
        
        # Normalize User-Item matrix
        norm_user_item = user_item.subtract(user_item.mean(axis=1), axis='rows')
        
        # User-User similarity matrix
        user_similarity = cosine_similarity(sparse.csr_matrix(norm_user_item.fillna(0)))
        df_user_sim = pd.DataFrame(user_similarity, index=user_item.index, columns=user_item.index)
        
        # Get content-based recommendations
        content_rec = get_content_similar_movies(user, df_user, df_content, df_content_sim)
        
        # Get collaborative filtering recommendations
        user_rec = get_user_similar_movies(user, 0.1, df_user, df_content, norm_user_item, df_user_sim)
        
        # Combine both approaches
        if not content_rec.empty and not user_rec.empty:
            content_user_scores = pd.merge(content_rec, user_rec, on='title', how='inner')
            content_user_scores['similarity_score'] = (content_user_scores['content_similarity'] + content_user_scores['user_similarity']) / 2
            top_scores = content_user_scores.sort_values(by='similarity_score', ascending=False)[:10]
            
            # Get final recommendations with ratings
            recommendations = pd.merge(df_content[['title','genres','imdb_rating', 'tmdb_rating']], 
                                     top_scores[['title','similarity_score']], on='title')
            recommendations.rename(columns={'title':'Movie Title', 'imdb_rating': 'IMDb Rating', 
                                          'tmdb_rating':'TMDB Rating', 'similarity_score':'Similarity Score'}, inplace=True)
            return recommendations.sort_values(by='Similarity Score', ascending=False)
        else:
            st.warning("⚠️ Not enough data for hybrid recommendations. Using content-based only.")
            return content_rec.head(10) if not content_rec.empty else user_rec.head(10)
            
    except Exception as e:
        st.error(f"Error in hybrid recommender: {str(e)}")
        return pd.DataFrame()

def main():
    # Main header
    st.markdown('<h1 class="main-header">🎬 Hybrid Movie Recommender</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📊 About")
        st.markdown("""
        This hybrid movie recommender combines:
        - **Content-based filtering**: Based on movie features
        - **Collaborative filtering**: Based on similar users
        - **Hybrid approach**: Best of both worlds!
        """)
        
        st.markdown("### 🎯 How it works")
        st.markdown("""
        1. Rate some movies you've watched
        2. Our AI analyzes your preferences
        3. Get personalized recommendations
        4. Discover new movies you'll love!
        """)
        
        st.markdown("### 📈 Dataset Info")
        st.markdown("""
        - **Movies**: 9,000+ movies
        - **Users**: 600+ users
        - **Ratings**: 100,000+ ratings
        - **Sources**: MovieLens, IMDb, TMDB
        """)
    
    # Load data
    with st.spinner("Loading movie database..."):
        df_content, df_user, df_content_sim, data_loaded = load_data()
    
    if not data_loaded:
        st.error("""
        ❌ **Setup Required!**
        
        Please run the following commands to set up the project:
        
        ```bash
        # Install dependencies
        pip install -r requirements.txt
        
        # Generate similarity matrix
        python generate_similarity_matrix.py
        ```
        """)
        return
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">🎭 Rate Your Movies</h2>', unsafe_allow_html=True)
        
        # Get number of movies to rate
        number = st.slider('How many movies would you like to rate?', 
                          min_value=3, max_value=20, value=5, step=1)
        
        # Movie rating interface
        new_user_data = []
        options = df_content['title'].values.tolist()
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**💡 Tip**: Rate more movies for better recommendations!")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Create rating interface
        for i in range(number):
            st.markdown(f"### Movie {i+1}")
            col_a, col_b = st.columns([3, 1])
            
            with col_a:
                movie = st.selectbox(f'Select movie {i+1}', 
                                   options=options, 
                                   key=f"movie_{i}",
                                   help="Search and select a movie you've watched")
            
            with col_b:
                rating = st.select_slider(f'Rate {movie.split(" (")[0] if " (" in movie else movie}', 
                                        options=[0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5], 
                                        value=3.0,
                                        key=f"rating_{i}")
            
            new_user_data.append((movie, rating))
            st.markdown("---")
    
    with col2:
        st.markdown('<h2 class="sub-header">🚀 Get Recommendations</h2>', unsafe_allow_html=True)
        
        if st.button('🎯 Get Personalized Recommendations', type='primary', use_container_width=True):
            if len(new_user_data) >= 3:
                with st.spinner("Analyzing your preferences..."):
                    try:
                        # Add new user data to user database
                        new_userId = df_user['user_id'].max() + 1
                        new_user = []
                        
                        for movie, rating in new_user_data:
                            movie_id = df_content.loc[df_content['title'] == movie, 'movie_id'].values[0]
                            genres = df_content.loc[df_content['title'] == movie, 'genres'].values[0]
                            year = df_content[df_content['title'] == movie]['year'].values[0]
                            
                            new_ratings = {
                                'user_id': new_userId,
                                'rating': rating,
                                'movie_id': movie_id,
                                'title': movie,
                                'genres': genres,
                                'year': year
                            }
                            new_user.append(new_ratings)
                        
                        df_new_user = pd.DataFrame(new_user).drop_duplicates()
                        df_user = pd.concat([df_user, df_new_user], ignore_index=True)
                        
                        # Get recommendations
                        recommendations = hybrid_recommender(new_userId, df_user, df_content, df_content_sim)
                        
                        if not recommendations.empty:
                            st.success("✅ Recommendations generated successfully!")
                            
                            # Display recommendations
                            st.markdown('<h3 class="sub-header">🎬 Your Personalized Recommendations</h3>', unsafe_allow_html=True)
                            
                            for idx, row in recommendations.iterrows():
                                with st.container():
                                    st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                                    col1, col2 = st.columns([3, 1])
                                    
                                    with col1:
                                        st.markdown(f"**{row['Movie Title']}**")
                                        st.markdown(f"*{row['genres']}*")
                                    
                                    with col2:
                                        st.markdown(f"**Similarity:** {row['Similarity Score']:.3f}")
                                        if 'IMDb Rating' in row and pd.notna(row['IMDb Rating']):
                                            st.markdown(f"**IMDb:** ⭐ {row['IMDb Rating']:.1f}")
                                        if 'TMDB Rating' in row and pd.notna(row['TMDB Rating']):
                                            st.markdown(f"**TMDB:** ⭐ {row['TMDB Rating']:.1f}")
                                    
                                    st.markdown("</div>", unsafe_allow_html=True)
                        else:
                            st.warning("⚠️ Could not generate recommendations. Please try rating more diverse movies.")
                            
                    except Exception as e:
                        st.error(f"❌ Error generating recommendations: {str(e)}")
            else:
                st.warning("⚠️ Please rate at least 3 movies to get recommendations.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with ❤️ using Streamlit | Data from MovieLens, IMDb, and TMDB</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()