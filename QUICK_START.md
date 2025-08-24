# 🚀 Quick Start Guide

Get the Hybrid Movie Recommender System up and running in 5 minutes!

## ⚡ Super Quick Setup

### Option 1: Automated Setup (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/Hybrid-Movie-Recommender.git
cd Hybrid-Movie-Recommender

# 2. Run the automated setup
python setup.py

# 3. Start the application
./run_app.sh  # On Linux/Mac
# OR
run_app.bat   # On Windows
```

### Option 2: Manual Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate similarity matrix
python generate_similarity_matrix.py

# 4. Start the app
cd recommender_app
streamlit run app.py
```

## 🎯 What You'll Get

- **Beautiful Web Interface** at `http://localhost:8501`
- **9,000+ Movies** in the database
- **Hybrid Recommendations** combining content and collaborative filtering
- **Real-time Analysis** of your movie preferences

## 🎬 How to Use

1. **Rate Movies**: Select and rate 3-20 movies you've watched
2. **Get Recommendations**: Click the button to receive personalized suggestions
3. **Discover**: Explore new movies based on your taste!

## 🔧 Troubleshooting

### Common Issues

**"Module not found" errors:**
```bash
pip install -r requirements.txt
```

**"Similarity matrix not found":**
```bash
python generate_similarity_matrix.py
```

**Port already in use:**
```bash
streamlit run app.py --server.port 8502
```

### Test Your Installation

```bash
python test_installation.py
```

## 📞 Need Help?

- Check the full [README.md](README.md) for detailed instructions
- Review [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) for technical details
- Run `python test_installation.py` to diagnose issues

---

**🎉 You're all set! Enjoy discovering new movies!**
