# RAG System with Elasticsearch and Open LLM

A Retrieval-Augmented Generation (RAG) system that indexes PDF documents from Google Drive and provides intelligent Q&A capabilities using Elasticsearch and open-source LLMs.

## Features

- **PDF Ingestion**: Automatically load and process PDFs from Google Drive
- **Hybrid Search**: Combines ELSER sparse embeddings, dense vectors, and BM25 keyword search
- **Open LLM Integration**: Uses Mistral, Llama, or other Hugging Face models
- **FastAPI Backend**: RESTful API for all operations
- **Streamlit UI**: Interactive web interface for queries
- **Guardrails**: Safety checks and grounded responses
- **Citations**: All answers include source documents and snippets

## Prerequisites

- Python 3.8+
- Elasticsearch 8.x running locally
- Google Drive API credentials
- 8GB+ RAM for running LLMs locally

## Quick Start

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd rag-system
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Set Up Elasticsearch

```bash
# Download and run Elasticsearch using Docker
docker run -d \
  --name elasticsearch \
  -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" \
  docker.elastic.co/elasticsearch/elasticsearch:8.11.0
```

### 4. Configure Google Drive API

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Create a new project or select existing
3. Enable Google Drive API
4. Create credentials (OAuth 2.0 Client ID)
5. Download credentials as `credentials.json`
6. Place in project root directory

### 5. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env file and update:
# - GOOGLE_DRIVE_FOLDER_ID with your actual folder ID
# - Other settings as needed
```

**Important**: Find your Google Drive folder ID:
1. Open the folder in Google Drive
2. Look at the URL: `https://drive.google.com/drive/folders/YOUR_FOLDER_ID_HERE`
3. Copy the ID and update in `.env`

### 6. Start the System

```bash
# Terminal 1: Start FastAPI server
python api/main.py

# Terminal 2: Start Streamlit UI
streamlit run ui/streamlit_app.py
```

### 7. Access the Application

- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **UI**: http://localhost:8501

## Using the System

### Via Web UI

1. Open http://localhost:8501
2. Enter your Google Drive folder ID in sidebar
3. Click "Ingest Documents" to load PDFs
4. Type your question and click "Get Answer"
5. View answer with citations

### Via API

```python
import requests

# Ingest documents
response = requests.post("http://localhost:8000/ingest", 
    json={"folder_id": "your_folder_id"})

# Query
response = requests.post("http://localhost:8000/query",
    json={
        "question": "What is the main topic?",
        "retrieval_mode": "hybrid",
        "top_k": 5
    })
print(response.json())
```

## Configuration Options

### LLM Options

**Option 1: Hugging Face Models** 
```bash
USE_OLLAMA=false
LLM_MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.1
```

**Option 2: Ollama**(default)
```bash

USE_OLLAMA=true
OLLAMA_BASE_URL=http://localhost:11434
```

### Retrieval Modes

- **hybrid**: Uses ELSER + Dense + BM25 with Reciprocal Rank Fusion
- **elser_only**: Uses only ELSER sparse embeddings

## Project Structure

```
rag-system/
├── src/               # Core modules
├── api/               # FastAPI application
├── ui/                # Streamlit interface
├── tests/             # Unit tests
├── credentials.json   # Google Drive API credentials
├── .env              # Environment configuration
└── requirements.txt   # Python dependencies
```

## Testing

```bash
# Run unit tests
pytest tests/

# Test ingestion
pytest tests/test_ingestion.py

# Test retrieval
pytest tests/test_retrieval.py
```

## Troubleshooting

### Elasticsearch Connection Error
- Ensure Elasticsearch is running: `curl http://localhost:9200`
- Check credentials in `.env`

### Google Drive Authentication Error
- Ensure `credentials.json` exists in root directory
- Delete `token.pickle` and re-authenticate

### Out of Memory Error
- Use Ollama instead of loading models locally
- Reduce `CHUNK_SIZE` in `.env`
- Use smaller embedding model

### No Documents Found
- Verify Google Drive folder ID is correct
- Ensure folder contains PDF files
- Check folder permissions

## API Endpoints

- `POST /query` - Query documents
- `POST /ingest` - Ingest documents from Google Drive  
- `GET /healthz` - Health check
- `GET /stats` - System statistics
- `DELETE /index` - Delete index


## Support

For issues or questions, please create a GitHub issue.