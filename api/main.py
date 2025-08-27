# api/main.py
# FastAPI application for the RAG system

import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import system modules
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.ingestion import PDFIngestion
from src.indexing import ElasticIndexer
from src.retrieval import DocumentRetriever
from src.generation import AnswerGenerator

# Set up logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RAG System API",
    description="Retrieval-Augmented Generation System with Elastic and Open LLM",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
ingestion = PDFIngestion()
indexer = ElasticIndexer()
retriever = DocumentRetriever()
generator = AnswerGenerator()


# Request/Response Models
class QueryRequest(BaseModel):
    """Request model for query endpoint"""
    question: str
    retrieval_mode: Optional[str] = "hybrid"  # "elser_only" or "hybrid"
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    answer: str
    citations: list
    metadata: dict


class IngestRequest(BaseModel):
    """Request model for ingestion endpoint"""
    folder_id: Optional[str] = None  # Google Drive folder ID


class IngestResponse(BaseModel):
    """Response model for ingestion endpoint"""
    status: str
    documents_processed: int
    chunks_created: int


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "RAG System API",
        "endpoints": [
            "/query",
            "/ingest",
            "/healthz",
            "/docs"
        ]
    }


@app.get("/healthz")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Elasticsearch connection
        es_status = indexer.es.ping()
        
        # Get index stats
        index_stats = indexer.get_index_stats()
        
        return {
            "status": "healthy",
            "elasticsearch": "connected" if es_status else "disconnected",
            "index_stats": index_stats
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Process a user query and return an answer with citations
    
    Args:
        request: Query request with question and optional parameters
    
    Returns:
        QueryResponse with answer and citations
    """
    try:
        logger.info(f"Processing query: {request.question}")
        
        # Retrieve relevant documents
        retrieved_docs = retriever.retrieve(
            query=request.question,
            mode=request.retrieval_mode,
            top_k=request.top_k
        )
        
        logger.info(f"Retrieved {len(retrieved_docs)} documents")
        
        # Generate answer
        result = generator.generate_answer(
            question=request.question,
            context=retrieved_docs
        )
        
        # Prepare response
        response = QueryResponse(
            answer=result['answer'],
            citations=result['citations'],
            metadata={
                'retrieval_mode': request.retrieval_mode,
                'documents_retrieved': len(retrieved_docs),
                'safe': result.get('safe', True),
                'grounded': result.get('grounded', True)
            }
        )
        
        return response
    
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    Ingest and index documents from Google Drive
    
    Args:
        request: Ingest request with optional folder ID
    
    Returns:
        IngestResponse with ingestion status
    """
    try:
        logger.info("Starting document ingestion")
        
        # Validate configuration
        Config.validate()
        
        # Process documents from Google Drive
        documents = ingestion.process_documents(request.folder_id)
        
        if not documents:
            raise HTTPException(
                status_code=404, 
                detail="No documents found in the specified folder"
            )
        
        logger.info(f"Processed {len(documents)} chunks")
        
        # Index documents in Elasticsearch
        indexed_count = indexer.index_documents(documents)
        
        # Prepare response
        response = IngestResponse(
            status="success",
            documents_processed=len(set(doc['metadata']['filename'] for doc in documents)),
            chunks_created=indexed_count
        )
        
        return response
    
    except ValueError as e:
        logger.error(f"Configuration error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error during ingestion: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_statistics():
    """Get system statistics"""
    try:
        index_stats = indexer.get_index_stats()
        
        return {
            "elasticsearch": {
                "connected": indexer.es.ping(),
                "index_name": Config.ELASTIC_INDEX_NAME,
                "total_documents": index_stats.get('total_documents', 0)
            },
            "configuration": {
                "retrieval_mode": Config.RETRIEVAL_MODE,
                "top_k": Config.TOP_K,
                "chunk_size": Config.CHUNK_SIZE,
                "llm_model": Config.LLM_MODEL_NAME if not Config.USE_OLLAMA else "Ollama"
            }
        }
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/index")
async def delete_index():
    """Delete the Elasticsearch index"""
    try:
        if indexer.es.indices.exists(index=Config.ELASTIC_INDEX_NAME):
            indexer.es.indices.delete(index=Config.ELASTIC_INDEX_NAME)
            return {"status": "success", "message": f"Index {Config.ELASTIC_INDEX_NAME} deleted"}
        else:
            return {"status": "info", "message": "Index does not exist"}
    except Exception as e:
        logger.error(f"Error deleting index: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Run the application
if __name__ == "__main__":
    # Validate configuration on startup
    try:
        Config.validate()
    except ValueError as e:
        logger.error(f"Configuration validation failed: {str(e)}")
        logger.error("Please update the configuration before starting the API")
    
    # Start the server
    uvicorn.run(
        app,
        host=Config.API_HOST,
        port=Config.API_PORT,
        reload=True
    )