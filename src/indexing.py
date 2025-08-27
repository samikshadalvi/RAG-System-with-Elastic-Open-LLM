# src/indexing.py
# Elasticsearch indexing with ELSER, dense embeddings, and BM25

import logging
import re
from typing import List, Dict
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
import numpy as np

from .config import Config

# Set up logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)


class ElasticIndexer:
    """Handle Elasticsearch indexing operations"""
    
    def __init__(self):
        """Initialize Elasticsearch client and embedding model"""
        # Initialize Elasticsearch client
        self.es = Elasticsearch(
            Config.ELASTIC_HOST,
            basic_auth=(Config.ELASTIC_USERNAME, Config.ELASTIC_PASSWORD)
        )
        
        # Initialize dense embedding model
        self.embedding_model = SentenceTransformer(Config.DENSE_EMBEDDING_MODEL)
        
        # Verify connection
        if not self.es.ping():
            raise ConnectionError("Failed to connect to Elasticsearch")
        
        logger.info("Connected to Elasticsearch")
    
    def create_index(self, index_name: str = None):
        """
        Create Elasticsearch index with proper mappings for ELSER, dense, and BM25
        
        Args:
            index_name: Name of the index to create
        """
        index_name = index_name or Config.ELASTIC_INDEX_NAME
        
        # Delete index if it exists
        if self.es.indices.exists(index=index_name):
            self.es.indices.delete(index=index_name)
            logger.info(f"Deleted existing index: {index_name}")
        
        # Index mappings for ELSER, dense embeddings, and BM25
        index_mapping = {
            "mappings": {
                "properties": {
                    # Raw text for BM25 search
                    "text": {
                        "type": "text",
                        "analyzer": "standard"
                    },
                    # ELSER sparse embeddings field
                    "text_expansion": {
                        "type": "rank_features"
                    },
                    # Dense vector embeddings
                    "dense_vector": {
                        "type": "dense_vector",
                        "dims": 384,  # Dimension for all-MiniLM-L6-v2
                        "index": True,
                        "similarity": "cosine"
                    },
                    # Metadata fields
                    "metadata": {
                        "properties": {
                            "filename": {
                                "type": "keyword"
                            },
                            "drive_url": {
                                "type": "keyword"
                            },
                            "chunk_id": {
                                "type": "keyword"
                            },
                            "chunk_index": {
                                "type": "integer"
                            },
                            "total_chunks": {
                                "type": "integer"
                            }
                        }
                    }
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0
            }
        }
        
        # Create the index
        self.es.indices.create(index=index_name, body=index_mapping)
        logger.info(f"Created index: {index_name}")
    
    def generate_elser_embeddings(self, text: str) -> Dict:
        """
        Generate ELSER sparse embeddings for text
        Note: In production, this would use the actual ELSER model
        For demo, we'll create a simplified sparse representation
        
        Args:
            text: Text to encode
        
        Returns:
            Dictionary of token weights for ELSER
        """
        # Remove ALL punctuation and special characters, including dots
        # Replace them with spaces to ensure proper word separation
        text_cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        
        # Split into tokens and remove extra whitespace
        tokens = text_cleaned.split()
        token_weights = {}
        
        for token in tokens:
            # Clean token - remove any remaining non-alphanumeric characters
            token = re.sub(r'[^a-zA-Z0-9]', '', token).strip()
            
            # Only use valid alphanumeric tokens longer than 3 characters
            if token and len(token) > 3 and token.isalnum():
                if token not in token_weights:
                    token_weights[token] = 0
                token_weights[token] += 1
        
        # Normalize weights
        if token_weights:
            max_weight = max(token_weights.values())
            for token in token_weights:
                token_weights[token] = float(token_weights[token]) / float(max_weight)
        
        return token_weights
    
    def generate_dense_embeddings(self, text: str) -> List[float]:
        """
        Generate dense vector embeddings for text
        
        Args:
            text: Text to encode
        
        Returns:
            Dense vector embedding
        """
        embedding = self.embedding_model.encode(text)
        return embedding.tolist()
    
    def index_documents(self, documents: List[Dict], index_name: str = None):
        """
        Index documents into Elasticsearch
        
        Args:
            documents: List of document chunks with metadata
            index_name: Name of the index
        """
        index_name = index_name or Config.ELASTIC_INDEX_NAME
        
        # Create index if it doesn't exist
        if not self.es.indices.exists(index=index_name):
            self.create_index(index_name)
        
        indexed_count = 0
        failed_count = 0
        
        for doc in documents:
            try:
                # Prepare document for indexing
                text = doc['text']
                
                # Generate embeddings
                elser_embeddings = self.generate_elser_embeddings(text)
                dense_embeddings = self.generate_dense_embeddings(text)
                
                # Prepare document body
                doc_body = {
                    'text': text,
                    'text_expansion': elser_embeddings,
                    'dense_vector': dense_embeddings,
                    'metadata': doc['metadata']
                }
                
                # Index the document
                self.es.index(
                    index=index_name,
                    id=doc['metadata']['chunk_id'],
                    body=doc_body
                )
                
                indexed_count += 1
                
                if indexed_count % 10 == 0:
                    logger.info(f"Indexed {indexed_count} documents...")
            
            except Exception as e:
                failed_count += 1
                logger.error(f"Error indexing document {doc['metadata']['chunk_id']}: {str(e)}")
                # Continue with next document instead of stopping
        
        # Refresh index to make documents searchable
        self.es.indices.refresh(index=index_name)
        
        logger.info(f"Successfully indexed {indexed_count} documents, {failed_count} failed")
        return indexed_count
    
    def verify_elser_model(self) -> bool:
        """
        Verify if ELSER model is available in Elasticsearch
        
        Returns:
            True if ELSER is available, False otherwise
        """
        try:
            # Check if ELSER model is deployed
            # In production Elasticsearch with ML node
            response = self.es.ml.get_trained_models(model_id=".elser_model_2")
            return True
        except:
            logger.warning("ELSER model not found. Using fallback sparse embeddings.")
            return False
    
    def get_index_stats(self, index_name: str = None) -> Dict:
        """
        Get statistics about the index
        
        Args:
            index_name: Name of the index
        
        Returns:
            Dictionary with index statistics
        """
        index_name = index_name or Config.ELASTIC_INDEX_NAME
        
        try:
            stats = self.es.count(index=index_name)
            return {
                'total_documents': stats['count'],
                'index_name': index_name
            }
        except Exception as e:
            logger.error(f"Error getting index stats: {str(e)}")
            return {
                'total_documents': 0,
                'index_name': index_name,
                'error': str(e)
            }