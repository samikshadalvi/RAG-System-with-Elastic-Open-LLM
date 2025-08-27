#!/usr/bin/env python3
# quickstart.py
# Quick setup and validation script for RAG System

import os
import sys
import subprocess
import shutil
from pathlib import Path


class Colors:
    """Terminal colors for output"""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text):
    """Print colored header"""
    print(f"\n{Colors.HEADER}{Colors.BOLD}{text}{Colors.ENDC}")


def print_success(text):
    """Print success message"""
    print(f"{Colors.OKGREEN}✓ {text}{Colors.ENDC}")


def print_warning(text):
    """Print warning message"""
    print(f"{Colors.WARNING}⚠ {text}{Colors.ENDC}")


def print_error(text):
    """Print error message"""
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")


def print_info(text):
    """Print info message"""
    print(f"{Colors.OKCYAN}ℹ {text}{Colors.ENDC}")


def check_python_version():
    """Check Python version"""
    print_header("Checking Python version...")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print_success(f"Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print_error(f"Python 3.8+ required. Found: {version.major}.{version.minor}")
        return False


def check_docker():
    """Check if Docker is installed and running"""
    print_header("Checking Docker...")
    
    # Check if Docker is installed
    if shutil.which("docker") is None:
        print_error("Docker not found. Please install Docker Desktop")
        print_info("Download from: https://www.docker.com/products/docker-desktop/")
        return False
    
    # Check if Docker is running
    try:
        subprocess.run(["docker", "ps"], capture_output=True, check=True)
        print_success("Docker is installed and running")
        return True
    except subprocess.CalledProcessError:
        print_error("Docker is installed but not running. Please start Docker Desktop")
        return False


def check_elasticsearch():
    """Check if Elasticsearch is accessible"""
    print_header("Checking Elasticsearch...")
    
    try:
        import requests
        response = requests.get("http://localhost:9200", timeout=5)
        if response.status_code == 200:
            print_success("Elasticsearch is running and accessible")
            return True
    except:
        print_warning("Elasticsearch not accessible. Will start with Docker")
        return False


def create_env_file():
    """Create .env file from template"""
    print_header("Setting up environment configuration...")
    
    if os.path.exists(".env"):
        print_info(".env file already exists")
        return True
    
    if not os.path.exists(".env.example"):
        print_error(".env.example not found")
        return False
    
    shutil.copy(".env.example", ".env")
    print_success(".env file created from template")
    print_warning("Please update GOOGLE_DRIVE_FOLDER_ID in .env file")
    return True


def check_google_credentials():
    """Check for Google Drive API credentials"""
    print_header("Checking Google Drive API credentials...")
    
    if os.path.exists("credentials.json"):
        print_success("Google Drive credentials file found")
        return True
    else:
        print_warning("credentials.json not found")
        print_info("Please set up Google Drive API:")
        print_info("1. Go to https://console.cloud.google.com")
        print_info("2. Create project and enable Google Drive API")
        print_info("3. Create OAuth 2.0 credentials")
        print_info("4. Download as credentials.json")
        return False


def install_dependencies():
    """Install Python dependencies"""
    print_header("Installing Python dependencies...")
    
    try:
        # Check if in virtual environment
        if sys.prefix == sys.base_prefix:
            print_warning("Not in a virtual environment. Creating one...")
            subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
            print_info("Virtual environment created. Please activate it:")
            if os.name == 'nt':  # Windows
                print_info("  .\\venv\\Scripts\\activate")
            else:  # Unix/MacOS
                print_info("  source venv/bin/activate")
            print_info("Then run this script again")
            return False
        
        # Upgrade pip
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                      capture_output=True)
        
        # Install requirements
        print_info("Installing requirements (this may take a few minutes)...")
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
                               capture_output=True, text=True)
        
        if result.returncode == 0:
            print_success("All dependencies installed successfully")
            return True
        else:
            print_error("Failed to install dependencies")
            print(result.stderr)
            return False
    
    except Exception as e:
        print_error(f"Error installing dependencies: {str(e)}")
        return False


def start_elasticsearch():
    """Start Elasticsearch using Docker Compose"""
    print_header("Starting Elasticsearch...")
    
    try:
        subprocess.run(["docker-compose", "up", "-d", "elasticsearch"], check=True)
        print_success("Elasticsearch container started")
        print_info("Waiting for Elasticsearch to be ready...")
        
        import time
        for i in range(30):
            try:
                import requests
                response = requests.get("http://localhost:9200", timeout=1)
                if response.status_code == 200:
                    print_success("Elasticsearch is ready!")
                    return True
            except:
                time.sleep(2)
                print(".", end="", flush=True)
        
        print_error("\nElasticsearch took too long to start")
        return False
    
    except Exception as e:
        print_error(f"Failed to start Elasticsearch: {str(e)}")
        return False


def validate_configuration():
    """Validate the configuration"""
    print_header("Validating configuration...")
    
    # Check if .env exists
    if not os.path.exists(".env"):
        print_error(".env file not found")
        return False
    
    # Load and check critical settings
    from dotenv import load_dotenv
    load_dotenv()
    
    folder_id = os.getenv("GOOGLE_DRIVE_FOLDER_ID")
    if not folder_id or folder_id == "YOUR_GOOGLE_DRIVE_FOLDER_ID_HERE":
        print_warning("GOOGLE_DRIVE_FOLDER_ID not configured in .env")
        print_info("Please update it with your actual Google Drive folder ID")
        return False
    
    print_success("Configuration validated")
    return True


def test_imports():
    """Test if all modules can be imported"""
    print_header("Testing module imports...")
    
    modules_to_test = [
        "fastapi",
        "streamlit",
        "elasticsearch",
        "transformers",
        "sentence_transformers",
        "PyPDF2",
        "googleapiclient"
    ]
    
    all_good = True
    for module in modules_to_test:
        try:
            __import__(module)
            print_success(f"  {module}")
        except ImportError as e:
            print_error(f"  {module}: {str(e)}")
            all_good = False
    
    return all_good


def main():
    """Main setup function"""
    print(f"{Colors.BOLD}{Colors.HEADER}")
    print("=" * 50)
    print("     RAG System - Quick Setup & Validation")
    print("=" * 50)
    print(f"{Colors.ENDC}")
    
    checks = [
        ("Python Version", check_python_version),
        ("Docker", check_docker),
        ("Environment File", create_env_file),
        ("Google Credentials", check_google_credentials),
        ("Dependencies", install_dependencies),
        ("Module Imports", test_imports),
        ("Elasticsearch", start_elasticsearch),
        ("Configuration", validate_configuration),
    ]
    
    results = []
    for name, check_func in checks:
        result = check_func()
        results.append((name, result))
        if not result and name in ["Python Version", "Dependencies"]:
            print_error(f"\n{name} check failed. Cannot continue.")
            break
    
    # Print summary
    print_header("Setup Summary")
    print("=" * 40)
    
    for name, result in results:
        status = "✓" if result else "✗"
        color = Colors.OKGREEN if result else Colors.FAIL
        print(f"{color}{status} {name}{Colors.ENDC}")
    
    # Next steps
    if all(r[1] for r in results):
        print_header("🎉 Setup Complete!")
        print_success("\nYour RAG system is ready to use!")
        print_info("\nTo start the system:")
        print_info("1. Terminal 1: python api/main.py")
        print_info("2. Terminal 2: streamlit run ui/streamlit_app.py")
        print_info("3. Open browser: http://localhost:8501")
    else:
        print_header("⚠ Setup Incomplete")
        print_warning("\nPlease address the issues above and run again")
        print_info("For detailed instructions, see README.md")
    
    print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()