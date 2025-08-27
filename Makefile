# Makefile
# Build automation for RAG System

.PHONY: help install setup run-elastic run-api run-ui run test clean docker-up docker-down

# Default target
help:
	@echo "RAG System - Available Commands:"
	@echo ""
	@echo "Setup Commands:"
	@echo "  make install      - Install Python dependencies"
	@echo "  make setup        - Complete setup (venv, dependencies, docker)"
	@echo ""
	@echo "Run Commands:"
	@echo "  make run-elastic  - Start Elasticsearch with Docker"
	@echo "  make run-api      - Start FastAPI server"
	@echo "  make run-ui       - Start Streamlit UI"
	@echo "  make run          - Run all services"
	@echo ""
	@echo "Docker Commands:"
	@echo "  make docker-up    - Start all Docker services"
	@echo "  make docker-down  - Stop all Docker services"
	@echo ""
	@echo "Testing & Cleanup:"
	@echo "  make test         - Run unit tests"
	@echo "  make clean        - Clean temporary files"

# Install Python dependencies
install:
	pip install --upgrade pip
	pip install -r requirements.txt

# Complete setup
setup: install docker-up
	@echo "Setup complete! Don't forget to:"
	@echo "1. Create .env file from .env.example"
	@echo "2. Add your Google Drive folder ID"
	@echo "3. Set up Google Drive API credentials"

# Run Elasticsearch with Docker
run-elastic:
	docker-compose up -d elasticsearch

# Run FastAPI server
run-api:
	python api/main.py

# Run Streamlit UI
run-ui:
	streamlit run ui/streamlit_app.py

# Run all services
run: docker-up
	@echo "Starting all services..."
	@echo "Starting API server in background..."
	python api/main.py &
	@echo "Starting Streamlit UI..."
	streamlit run ui/streamlit_app.py

# Docker commands
docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

# Run tests
test:
	pytest tests/ -v

# Clean temporary files
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.log" -delete
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage
	rm -rf build dist *.egg-info

# Create virtual environment (optional)
venv:
	python -m venv venv
	@echo "Virtual environment created. Activate with:"
	@echo "  source venv/bin/activate (Linux/Mac)"
	@echo "  venv\\Scripts\\activate (Windows)"

# Format code with black
format:
	black src/ api/ ui/ tests/

# Lint code
lint:
	pylint src/ api/ ui/

# Check Elasticsearch health
check-elastic:
	curl -X GET "localhost:9200/_cluster/health?pretty"

# Quick start for development
dev: docker-up
	@echo "Starting development environment..."
	@echo "Elasticsearch is starting at http://localhost:9200"
	@echo "Run 'make run-api' in one terminal"
	@echo "Run 'make run-ui' in another terminal"