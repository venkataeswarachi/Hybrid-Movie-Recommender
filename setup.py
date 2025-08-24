#!/usr/bin/env python3
"""
Setup script for Hybrid Movie Recommender System
Automates the installation and setup process
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def print_banner():
    """Print setup banner"""
    print("=" * 60)
    print("🎬 Hybrid Movie Recommender System Setup")
    print("=" * 60)
    print()

def check_python_version():
    """Check if Python version is compatible"""
    print("🔍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def create_virtual_environment():
    """Create virtual environment"""
    print("\n🔧 Creating virtual environment...")
    
    venv_path = Path("venv")
    if venv_path.exists():
        print("⚠️  Virtual environment already exists")
        response = input("Do you want to recreate it? (y/N): ").lower()
        if response == 'y':
            import shutil
            shutil.rmtree(venv_path)
        else:
            print("✅ Using existing virtual environment")
            return True
    
    try:
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✅ Virtual environment created successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False

def get_activate_command():
    """Get the appropriate activate command for the OS"""
    if platform.system() == "Windows":
        return "venv\\Scripts\\activate"
    else:
        return "source venv/bin/activate"

def install_dependencies():
    """Install required dependencies"""
    print("\n📦 Installing dependencies...")
    
    # Get the appropriate pip command
    if platform.system() == "Windows":
        pip_cmd = "venv\\Scripts\\pip"
    else:
        pip_cmd = "venv/bin/pip"
    
    try:
        # Upgrade pip first
        subprocess.run([pip_cmd, "install", "--upgrade", "pip"], check=True)
        print("✅ pip upgraded")
        
        # Install requirements
        subprocess.run([pip_cmd, "install", "-r", "requirements.txt"], check=True)
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def check_data_files():
    """Check if required data files exist"""
    print("\n📁 Checking data files...")
    
    required_files = [
        "data/content.csv",
        "data/ratings_title.csv"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ Missing data files:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        print("\nPlease ensure all data files are present in the data/ directory")
        return False
    
    print("✅ All data files found")
    return True

def generate_similarity_matrix():
    """Generate the similarity matrix"""
    print("\n🧮 Generating similarity matrix...")
    
    # Check if similarity matrix already exists
    if Path("recommender_app/movie_similarity_matrix.pkl").exists():
        print("⚠️  Similarity matrix already exists")
        response = input("Do you want to regenerate it? (y/N): ").lower()
        if response != 'y':
            print("✅ Using existing similarity matrix")
            return True
    
    # Get the appropriate python command
    if platform.system() == "Windows":
        python_cmd = "venv\\Scripts\\python"
    else:
        python_cmd = "venv/bin/python"
    
    try:
        subprocess.run([python_cmd, "generate_similarity_matrix.py"], check=True)
        print("✅ Similarity matrix generated successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to generate similarity matrix: {e}")
        return False

def create_run_script():
    """Create a run script for easy startup"""
    print("\n🚀 Creating run script...")
    
    if platform.system() == "Windows":
        script_content = """@echo off
echo Starting Hybrid Movie Recommender...
call venv\\Scripts\\activate
cd recommender_app
streamlit run app.py
pause
"""
        script_path = "run_app.bat"
    else:
        script_content = """#!/bin/bash
echo "Starting Hybrid Movie Recommender..."
source venv/bin/activate
cd recommender_app
streamlit run app.py
"""
        script_path = "run_app.sh"
        # Make executable
        os.chmod(script_path, 0o755)
    
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"✅ Run script created: {script_path}")

def print_success_message():
    """Print success message with next steps"""
    print("\n" + "=" * 60)
    print("🎉 Setup completed successfully!")
    print("=" * 60)
    print()
    print("🚀 To start the application:")
    print()
    
    if platform.system() == "Windows":
        print("   Option 1: Double-click 'run_app.bat'")
        print("   Option 2: Run these commands:")
        print("     venv\\Scripts\\activate")
        print("     cd recommender_app")
        print("     streamlit run app.py")
    else:
        print("   Option 1: Run './run_app.sh'")
        print("   Option 2: Run these commands:")
        print("     source venv/bin/activate")
        print("     cd recommender_app")
        print("     streamlit run app.py")
    
    print()
    print("🌐 The application will open at: http://localhost:8501")
    print()
    print("📚 For more information, see README.md")
    print("=" * 60)

def main():
    """Main setup function"""
    print_banner()
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create virtual environment
    if not create_virtual_environment():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Check data files
    if not check_data_files():
        sys.exit(1)
    
    # Generate similarity matrix
    if not generate_similarity_matrix():
        sys.exit(1)
    
    # Create run script
    create_run_script()
    
    # Print success message
    print_success_message()

if __name__ == "__main__":
    main()
