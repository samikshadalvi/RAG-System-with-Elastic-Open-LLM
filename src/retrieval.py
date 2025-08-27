# src/retrieval.py
# Retrieval logic for ELSER, dense, and BM25 search with hybrid support

import logging
from typing import List, Dict, Tuple
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
import numpy as np

from .config import Config
from .indexing import ElasticIndexer

# Set up logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)


class DocumentRetriever:
    """Handle document retrieval from Elasticsearch"""
    
    def __init__(self):
        """Initialize retriever with Elasticsearch client and embedding model"""
        # Initialize Elasticsearch client
        self.es = Elasticsearch(
            Config.ELASTIC_HOST,
            basic_auth=(Config.ELASTIC_USERNAME, Config.ELASTIC_PASSWORD)
        )
        
        # Initialize embedding model for query encoding
        self.embedding_model = SentenceTransformer(Config.DENSE_EMBEDDING_MODEL)
        
        # Initialize indexer for ELSER encoding
        self.indexer = ElasticIndexer()
    
    def bm25_search(self, query: str, top_k: int = 5, index_name: str = None) -> List[Dict]:
        """
        Perform BM25 keyword search
        
        Args:
            query: Search query
            top_k: Number of results to return
            index_name: Name of the index to search
        
        Returns:
            List of search results with scores
        """
        index_name = index_name or Config.ELASTIC_INDEX_NAME
        
        search_body = {
            "query": {
                "match": {
                    "text": {
                        "query": query,
                        "operator": "or"
                    }
                }
            },
            "size": top_k
        }
        
        try:
            response = self.es.search(index=index_name, body=search_body)
            
            results = []
            for hit in response['hits']['hits']:
                results.append({
                    'text': hit['_source']['text'],
                    'metadata': hit['_source']['metadata'],
                    'score': hit['_score'],
                    'retrieval_method': 'bm25'
                })
            
            return results
        
        except Exception as e:
            logger.error(f"Error in BM25 search: {str(e)}")
            return []
    
    def elser_search(self, query: str, top_k: int = 5, index_name: str = None) -> List[Dict]:
        """
        Perform ELSER sparse embedding search
        
        Args:
            query: Search query
            top_k: Number of results to return
            index_name: Name of the index to search
        
        Returns:
            List of search results with scores
        """
        index_name = index_name or Config.ELASTIC_INDEX_NAME
        
        # Generate ELSER embeddings for the query
        query_expansion = self.indexer.generate_elser_embeddings(query)
        
        # Build rank_feature query for ELSER
        features = []
        for token, weight in query_expansion.items():
            features.append({
                "rank_feature": {
                    "field": f"text_expansion.{token}",
                    "boost": weight
                }
            })
        
        if not features:
            logger.warning("No ELSER features generated for query")
            return []
        
        search_body = {
            "query": {
                "bool": {
                    "should": features,
                    "minimum_should_match": 1
                }
            },
            "size": top_k
        }
        
        try:
            response = self.es.search(index=index_name, body=search_body)
            
            results = []
            for hit in response['hits']['hits']:
                results.append({
                    'text': hit['_source']['text'],
                    'metadata': hit['_source']['metadata'],
                    'score': hit['_score'],
                    'retrieval_method': 'elser'
                })
            
            return results
        
        except Exception as e:
            logger.error(f"Error in ELSER search: {str(e)}")
            return []
    
    def dense_vector_search(self, query: str, top_k: int = 5, index_name: str = None) -> List[Dict]:
        """
        Perform dense vector similarity search
        
        Args:
            query: Search query
            top_k: Number of results to return
            index_name: Name of the index to search
        
        Returns:
            List of search results with scores
        """
        index_name = index_name or Config.ELASTIC_INDEX_NAME
        
        # Generate dense embedding for the query
        query_embedding = self.embedding_model.encode(query).tolist()
        
        search_body = {
            "knn": {
                "field": "dense_vector",
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": top_k * 2
            }
        }
        
        try:
            response = self.es.search(index=index_name, body=search_body)
            
            results = []
            for hit in response['hits']['hits']:
                results.append({
                    'text': hit['_source']['text'],
                    'metadata': hit['_source']['metadata'],
                    'score': hit['_score'],
                    'retrieval_method': 'dense'
                })
            
            return results
        
        except Exception as e:
            logger.error(f"Error in dense vector search: {str(e)}")
            return []
    
    def reciprocal_rank_fusion(self, result_sets: List[List[Dict]], k: int = 60) -> List[Dict]:
        """
        Perform Reciprocal Rank Fusion to combine multiple result sets
        
        Args:
            result_sets: List of result sets from different retrieval methods
            k: RRF parameter (default 60)
        
        Returns:
            Fused and re-ranked results
        """
        # Dictionary to store RRF scores
        doc_scores = {}
        
        for result_set in result_sets:
            for rank, result in enumerate(result_set):
                # Use chunk_id as unique identifier
                doc_id = result['metadata']['chunk_id']
                
                # Calculate RRF score
                rrf_score = 1 / (k + rank + 1)
                
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'result': result,
                        'rrf_score': 0,
                        'methods': []
                    }
                
                doc_scores[doc_id]['rrf_score'] += rrf_score
                doc_scores[doc_id]['methods'].append(result['retrieval_method'])
        
        # Sort by RRF score
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x['rrf_score'],
            reverse=True
        )
        
        # Format results
        fused_results = []
        for doc in sorted_docs:
            result = doc['result'].copy()
            result['rrf_score'] = doc['rrf_score']
            result['retrieval_methods'] = doc['methods']
            fused_results.append(result)
        
        return fused_results
    
    def hybrid_search(self, query: str, top_k: int = 5, index_name: str = None) -> List[Dict]:
        """
        Perform hybrid search combining ELSER, dense, and BM25 with RRF
        
        Args:
            query: Search query
            top_k: Number of results to return
            index_name: Name of the index to search
        
        Returns:
            List of search results with hybrid scoring
        """
        logger.info(f"Performing hybrid search for: {query}")
        
        # Get results from all three methods
        bm25_results = self.bm25_search(query, top_k * 2, index_name)
        elser_results = self.elser_search(query, top_k * 2, index_name)
        dense_results = self.dense_vector_search(query, top_k * 2, index_name)
        
        # Log retrieval counts
        logger.info(f"Retrieved - BM25: {len(bm25_results)}, ELSER: {len(elser_results)}, Dense: {len(dense_results)}")
        
        # Combine results using RRF
        result_sets = [bm25_results, elser_results, dense_results]
        fused_results = self.reciprocal_rank_fusion(result_sets)
        
        # Return top_k results
        return fused_results[:top_k]
    
    def retrieve(self, query: str, mode: str = None, top_k: int = None, index_name: str = None) -> List[Dict]:
        """
        Main retrieval function supporting different modes
        
        Args:
            query: Search query
            mode: Retrieval mode ('elser_only' or 'hybrid')
            top_k: Number of results to return
            index_name: Name of the index to search
        
        Returns:
            List of retrieved documents with scores
        """
        mode = mode or Config.RETRIEVAL_MODE
        top_k = top_k or Config.TOP_K
        
        if mode == "elser_only":
            logger.info("Using ELSER-only retrieval")
            return self.elser_search(query, top_k, index_name)
        elif mode == "hybrid":
            logger.info("Using hybrid retrieval")
            return self.hybrid_search(query, top_k, index_name)
        else:
            logger.warning(f"Unknown retrieval mode: {mode}, defaulting to hybrid")
            return self.hybrid_search(query, top_k, index_name)