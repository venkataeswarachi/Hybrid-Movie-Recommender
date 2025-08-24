# 🎬 Hybrid Movie Recommender System

A sophisticated hybrid movie recommendation system that combines content-based and collaborative filtering approaches to provide personalized movie recommendations. Built with Python, Streamlit, and machine learning techniques.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Detailed Setup](#detailed-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This hybrid movie recommender system leverages advanced machine learning techniques to provide personalized movie recommendations. It combines:

- **Content-based filtering**: Analyzes movie features (genre, plot, cast, director, etc.)
- **Collaborative filtering**: Finds similar users based on rating patterns
- **Hybrid approach**: Combines both methods for optimal recommendations

The system uses data from MovieLens, IMDb, and TMDB to create a comprehensive movie database with over 9,000 movies and 100,000+ ratings.

## ✨ Features

- 🎭 **Interactive Web Interface**: Beautiful Streamlit-based UI
- 🧠 **Hybrid Recommendation Engine**: Combines content-based and collaborative filtering
- 📊 **Real-time Analysis**: Dynamic similarity calculations
- 🎯 **Personalized Results**: Tailored recommendations based on user preferences
- 📱 **Responsive Design**: Works on desktop and mobile devices
- 🔍 **Advanced Search**: Easy movie selection with search functionality
- 📈 **Rating System**: 0.5-5 star rating scale
- 🎨 **Modern UI**: Clean, intuitive interface with custom styling

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   User Input    │    │  Content-Based  │    │ Collaborative   │
│   (Ratings)     │───▶│   Filtering     │    │   Filtering     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                       │
                                ▼                       ▼
                       ┌─────────────────────────────────────┐
                       │         Hybrid Engine               │
                       │    (Combines both approaches)       │
                       └─────────────────────────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │  Final Results  │
                       │ (Top 10 Movies) │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- 4GB+ RAM (for similarity matrix generation)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/Hybrid-Movie-Recommender.git
   cd Hybrid-Movie-Recommender
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate similarity matrix**
   ```bash
   python generate_similarity_matrix.py
   ```

5. **Run the application**
   ```bash
   cd recommender_app
   streamlit run app.py
   ```

6. **Open your browser**
   Navigate to `http://localhost:8501`

## 📖 Detailed Setup

### Step 1: Environment Setup

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate     # Windows

# Upgrade pip
pip install --upgrade pip
```

### Step 2: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

**Required Packages:**
- `streamlit>=1.28.0` - Web application framework
- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical computing
- `scikit-learn>=1.3.0` - Machine learning
- `scipy>=1.11.0` - Scientific computing
- `matplotlib>=3.7.0` - Plotting
- `seaborn>=0.12.0` - Statistical visualization
- `nltk>=3.8.0` - Natural language processing
- `jupyter>=1.0.0` - Jupyter notebooks

### Step 3: Data Preparation

The project includes pre-processed data files:
- `data/content.csv` - Movie metadata (9,000+ movies)
- `data/ratings_title.csv` - User ratings (100,000+ ratings)

### Step 4: Generate Similarity Matrix

```bash
# This creates the movie similarity matrix using TF-IDF and cosine similarity
python generate_similarity_matrix.py
```

**What this does:**
- Loads movie data from `data/content.csv`
- Performs text preprocessing (lemmatization, stopword removal)
- Applies TF-IDF vectorization
- Calculates cosine similarity between all movies
- Saves similarity matrix to `recommender_app/movie_similarity_matrix.pkl`

### Step 5: Launch Application

```bash
cd recommender_app
streamlit run app.py
```

## 🎮 Usage

### Using the Web Interface

1. **Open the application** in your browser
2. **Select number of movies** to rate (3-20 recommended)
3. **Choose movies** from the dropdown menu
4. **Rate each movie** using the slider (0.5-5 stars)
5. **Click "Get Recommendations"** to receive personalized suggestions
6. **Browse results** with similarity scores and ratings

### Example Workflow

```
1. Rate 5 movies you've watched:
   - "The Shawshank Redemption" ⭐⭐⭐⭐⭐
   - "The Godfather" ⭐⭐⭐⭐⭐
   - "Pulp Fiction" ⭐⭐⭐⭐
   - "Fight Club" ⭐⭐⭐⭐
   - "Inception" ⭐⭐⭐⭐⭐

2. Get recommendations like:
   - "The Green Mile" (Similarity: 0.892)
   - "Goodfellas" (Similarity: 0.845)
   - "The Departed" (Similarity: 0.823)
   - "Memento" (Similarity: 0.801)
   - "The Matrix" (Similarity: 0.789)
```

## 📁 Project Structure

```
Hybrid-Movie-Recommender/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── generate_similarity_matrix.py       # Similarity matrix generator
├── data/                               # Data files
│   ├── content.csv                     # Movie metadata
│   └── ratings_title.csv               # User ratings
├── code/                               # Jupyter notebooks
│   ├── 1-Data-Cleaning-EDA.ipynb      # Data exploration
│   ├── 2-Content-Based-Filtering.ipynb # Content-based approach
│   ├── 3-Collaborative-Filtering.ipynb # Collaborative approach
│   └── 4-Hybrid-Recommendation-System.ipynb # Hybrid system
├── recommender_app/                    # Streamlit application
│   ├── app.py                         # Main application
│   ├── functions.py                   # Helper functions
│   ├── clean_content.csv              # Processed movie data
│   ├── ratings_title.csv              # Processed ratings
│   └── movie_similarity_matrix.pkl    # Generated similarity matrix
└── images/                            # Project images and charts
```

## 🔧 Technical Details

### Recommendation Algorithms

#### 1. Content-Based Filtering
- **Features**: Genre, plot synopsis, tagline, keywords, director, cast
- **Processing**: TF-IDF vectorization, sentiment analysis
- **Similarity**: Cosine similarity between movie vectors
- **Advantages**: No cold start, scalable, personalized
- **Limitations**: Limited diversity, feature dependency

#### 2. Collaborative Filtering
- **Approach**: User-based collaborative filtering
- **Matrix**: User-item rating matrix
- **Similarity**: Cosine similarity between users
- **Prediction**: Weighted average of similar users' ratings
- **Advantages**: Diverse recommendations, popularity awareness
- **Limitations**: Cold start problem, sparsity issues

#### 3. Hybrid Approach
- **Combination**: Average of content-based and collaborative scores
- **Weighting**: Equal weights (0.5 each)
- **Threshold**: 0.1 similarity threshold for collaborative filtering
- **Output**: Top 10 recommendations ranked by similarity score

### Data Processing Pipeline

```
Raw Data → Text Cleaning → Feature Engineering → Vectorization → Similarity Calculation
    ↓
Movie Metadata + User Ratings → Hybrid Engine → Personalized Recommendations
```

### Performance Metrics

- **Dataset Size**: 9,541 movies, 610 users, 100,000+ ratings
- **Processing Time**: ~2-3 minutes for similarity matrix generation
- **Memory Usage**: ~500MB for similarity matrix
- **Recommendation Speed**: <1 second per user

## 📚 API Reference

### Main Functions

#### `hybrid_recommender(user_id)`
Generates hybrid movie recommendations for a given user.

**Parameters:**
- `user_id` (int): Unique user identifier

**Returns:**
- `DataFrame`: Top 10 movie recommendations with similarity scores

#### `get_content_similar_movies(user_id)`
Generates content-based movie recommendations.

**Parameters:**
- `user_id` (int): Unique user identifier

**Returns:**
- `DataFrame`: Content-based recommendations

#### `get_user_similar_movies(user_id, threshold)`
Generates collaborative filtering recommendations.

**Parameters:**
- `user_id` (int): Unique user identifier
- `threshold` (float): Similarity threshold (default: 0.1)

**Returns:**
- `DataFrame`: Collaborative filtering recommendations

## 🔍 Troubleshooting

### Common Issues

#### 1. "ModuleNotFoundError: No module named 'sklearn'"
```bash
# Solution: Install missing dependencies
pip install -r requirements.txt
```

#### 2. "Similarity matrix not found"
```bash
# Solution: Generate the similarity matrix
python generate_similarity_matrix.py
```

#### 3. "Memory error during similarity matrix generation"
```bash
# Solution: Close other applications or use a machine with more RAM
# The process requires ~4GB of available memory
```

#### 4. "Streamlit not found"
```bash
# Solution: Install Streamlit
pip install streamlit
```

#### 5. "Port 8501 already in use"
```bash
# Solution: Use a different port
streamlit run app.py --server.port 8502
```

### Performance Optimization

- **For large datasets**: Consider using sparse matrices
- **For faster recommendations**: Pre-compute similarity matrices
- **For memory efficiency**: Use chunked processing

### Debug Mode

```bash
# Run with debug information
streamlit run app.py --logger.level debug
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Add tests** if applicable
5. **Commit your changes**: `git commit -m 'Add amazing feature'`
6. **Push to the branch**: `git push origin feature/amazing-feature`
7. **Open a Pull Request**

### Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/Hybrid-Movie-Recommender.git
cd Hybrid-Movie-Recommender

# Create development environment
python -m venv dev_env
source dev_env/bin/activate
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MovieLens**: For providing the user rating dataset
- **IMDb**: For movie metadata and ratings
- **TMDB**: For additional movie information
- **Streamlit**: For the web application framework
- **scikit-learn**: For machine learning algorithms
