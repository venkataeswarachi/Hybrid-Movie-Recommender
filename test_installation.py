#!/usr/bin/env python3
"""
Test script for Hybrid Movie Recommender System
Verifies that all components are working correctly
"""

import sys
import os
import importlib
import pandas as pd
import pickle
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'streamlit',
        'pandas',
        'numpy',
        'scikit-learn',
        'scipy',
        'matplotlib',
        'seaborn',
        'nltk'
    ]
    
    failed_imports = []
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError as e:
            print(f"❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    
    print("✅ All packages imported successfully")
    return True

def test_data_files():
    """Test if data files exist and can be loaded"""
    print("\n📁 Testing data files...")
    
    data_files = [
        ("data/content.csv", "Movie content data"),
        ("data/ratings_title.csv", "User ratings data"),
        ("recommender_app/clean_content.csv", "Processed content data"),
        ("recommender_app/ratings_title.csv", "Processed ratings data")
    ]
    
    for file_path, description in data_files:
        if Path(file_path).exists():
            try:
                df = pd.read_csv(file_path)
                print(f"✅ {description}: {len(df)} rows")
            except Exception as e:
                print(f"❌ {description}: Error reading file - {e}")
                return False
        else:
            print(f"❌ {description}: File not found")
            return False
    
    return True

def test_similarity_matrix():
    """Test if similarity matrix exists and can be loaded"""
    print("\n🧮 Testing similarity matrix...")
    
    matrix_path = "recommender_app/movie_similarity_matrix.pkl"
    if Path(matrix_path).exists():
        try:
            with open(matrix_path, 'rb') as f:
                similarity_matrix = pickle.load(f)
            print(f"✅ Similarity matrix loaded: {similarity_matrix.shape}")
            return True
        except Exception as e:
            print(f"❌ Error loading similarity matrix: {e}")
            return False
    else:
        print("❌ Similarity matrix not found")
        return False

def test_app_functions():
    """Test if app functions can be imported and work"""
    print("\n🔧 Testing app functions...")
    
    try:
        # Add recommender_app to path
        sys.path.append('recommender_app')
        from functions import *
        print("✅ App functions imported successfully")
        return True
    except Exception as e:
        print(f"❌ Error importing app functions: {e}")
        return False

def test_streamlit_app():
    """Test if Streamlit app can be started"""
    print("\n🌐 Testing Streamlit app...")
    
    app_path = "recommender_app/app.py"
    if Path(app_path).exists():
        try:
            # Try to import the app
            sys.path.append('recommender_app')
            import app
            print("✅ Streamlit app can be imported")
            return True
        except Exception as e:
            print(f"❌ Error importing Streamlit app: {e}")
            return False
    else:
        print("❌ Streamlit app not found")
        return False

def run_sample_recommendation():
    """Run a sample recommendation to test the system"""
    print("\n🎯 Testing recommendation system...")
    
    try:
        # Load data
        df_content = pd.read_csv('recommender_app/clean_content.csv')
        df_user = pd.read_csv('recommender_app/ratings_title.csv')
        
        # Create a sample user with some ratings
        sample_user_data = [
            ("The Shawshank Redemption (1994)", 5.0),
            ("The Godfather (1972)", 5.0),
            ("Pulp Fiction (1994)", 4.0)
        ]
        
        # Add sample user to dataset
        new_user_id = df_user['user_id'].max() + 1
        new_ratings = []
        
        for movie_title, rating in sample_user_data:
            movie_data = df_content[df_content['title'] == movie_title]
            if not movie_data.empty:
                new_rating = {
                    'user_id': new_user_id,
                    'rating': rating,
                    'movie_id': movie_data.iloc[0]['movie_id'],
                    'title': movie_title,
                    'genres': movie_data.iloc[0]['genres'],
                    'year': movie_data.iloc[0]['year']
                }
                new_ratings.append(new_rating)
        
        if new_ratings:
            df_new_user = pd.DataFrame(new_ratings)
            df_user = pd.concat([df_user, df_new_user], ignore_index=True)
            print("✅ Sample user created successfully")
            return True
        else:
            print("❌ Could not create sample user")
            return False
            
    except Exception as e:
        print(f"❌ Error in sample recommendation: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("🧪 Hybrid Movie Recommender System - Installation Test")
    print("=" * 60)
    print()
    
    tests = [
        ("Package Imports", test_imports),
        ("Data Files", test_data_files),
        ("Similarity Matrix", test_similarity_matrix),
        ("App Functions", test_app_functions),
        ("Streamlit App", test_streamlit_app),
        ("Sample Recommendation", run_sample_recommendation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 Running: {test_name}")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} failed")
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\n🚀 To start the application:")
        print("   cd recommender_app")
        print("   streamlit run app.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\n💡 Common solutions:")
        print("   - Run 'python setup.py' to complete installation")
        print("   - Check that all data files are present")
        print("   - Ensure virtual environment is activated")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
