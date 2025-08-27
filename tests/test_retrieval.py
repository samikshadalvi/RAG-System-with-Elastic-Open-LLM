# tests/test_retrieval.py
# Unit tests for document retrieval module

import pytest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import DocumentRetriever
from unittest.mock import Mock, patch, MagicMock


class TestDocumentRetriever:
    """Test cases for document retrieval functionality"""
    
    @pytest.fixture
    def retriever(self):
        """Create DocumentRetriever instance with mocked Elasticsearch"""
        with patch('src.retrieval.Elasticsearch'):
            with patch('src.retrieval.SentenceTransformer'):
                retriever = DocumentRetriever()
                retriever.es = Mock()
                retriever.embedding_model = Mock()
                retriever.indexer = Mock()
                return retriever
    
    def test_bm25_search(self, retriever):
        """Test BM25 keyword search"""
        # Mock Elasticsearch response
        mock_response = {
            'hits': {
                'hits': [
                    {
                        '_score': 5.0,
                        '_source': {
                            'text': 'Sample document text',
                            'metadata': {
                                'filename': 'test.pdf',
                                'chunk_id': 'test_1'
                            }
                        }
                    }
                ]
            }
        }
        
        retriever.es.search.return_value = mock_response
        
        results = retriever.bm25_search("sample query", top_k=5)
        
        assert len(results) == 1
        assert results[0]['text'] == 'Sample document text'
        assert results[0]['score'] == 5.0
        assert results[0]['retrieval_method'] == 'bm25'
    
    def test_dense_vector_search(self, retriever):
        """Test dense vector similarity search"""
        # Mock embedding generation
        retriever.embedding_model.encode.return_value = [0.1, 0.2, 0.3]
        
        # Mock Elasticsearch response
        mock_response = {
            'hits': {
                'hits': [
                    {
                        '_score': 0.95,
                        '_source': {
                            'text': 'Vector search result',
                            'metadata': {
                                'filename': 'vector.pdf',
                                'chunk_id': 'vec_1'
                            }
                        }
                    }
                ]
            }
        }
        
        retriever.es.search.return_value = mock_response
        
        results = retriever.dense_vector_search("vector query", top_k=5)
        
        assert len(results) == 1
        assert results[0]['text'] == 'Vector search result'
        assert results[0]['score'] == 0.95
        assert results[0]['retrieval_method'] == 'dense'
    
    def test_elser_search(self, retriever):
        """Test ELSER sparse embedding search"""
        # Mock ELSER embedding generation
        retriever.indexer.generate_elser_embeddings.return_value = {
            'token1': 0.8,
            'token2': 0.6
        }
        
        # Mock Elasticsearch response
        mock_response = {
            'hits': {
                'hits': [
                    {
                        '_score': 7.5,
                        '_source': {
                            'text': 'ELSER search result',
                            'metadata': {
                                'filename': 'elser.pdf',
                                'chunk_id': 'elser_1'
                            }
                        }
                    }
                ]
            }
        }
        
        retriever.es.search.return_value = mock_response
        
        results = retriever.elser_search("elser query", top_k=5)
        
        assert len(results) == 1
        assert results[0]['text'] == 'ELSER search result'
        assert results[0]['retrieval_method'] == 'elser'
    
    def test_reciprocal_rank_fusion(self, retriever):
        """Test RRF combination of multiple result sets"""
        # Create mock result sets
        bm25_results = [
            {
                'text': 'Doc A',
                'metadata': {'chunk_id': 'a'},
                'score': 5.0,
                'retrieval_method': 'bm25'
            },
            {
                'text': 'Doc B',
                'metadata': {'chunk_id': 'b'},
                'score': 4.0,
                'retrieval_method': 'bm25'
            }
        ]
        
        dense_results = [
            {
                'text': 'Doc B',
                'metadata': {'chunk_id': 'b'},
                'score': 0.9,
                'retrieval_method': 'dense'
            },
            {
                'text': 'Doc C',
                'metadata': {'chunk_id': 'c'},
                'score': 0.8,
                'retrieval_method': 'dense'
            }
        ]
        
        # Perform RRF
        fused_results = retriever.reciprocal_rank_fusion(
            [bm25_results, dense_results],
            k=60
        )
        
        # Doc B should rank highest (appears in both lists)
        assert len(fused_results) == 3
        assert fused_results[0]['metadata']['chunk_id'] == 'b'
        assert 'rrf_score' in fused_results[0]
        assert len(fused_results[0]['retrieval_methods']) == 2
    
    def test_hybrid_search(self, retriever):
        """Test hybrid search combining all methods"""
        # Mock individual search methods
        with patch.object(retriever, 'bm25_search') as mock_bm25:
            with patch.object(retriever, 'elser_search') as mock_elser:
                with patch.object(retriever, 'dense_vector_search') as mock_dense:
                    
                    mock_bm25.return_value = [
                        {'text': 'BM25 result', 'metadata': {'chunk_id': '1'}, 
                         'score': 5.0, 'retrieval_method': 'bm25'}
                    ]
                    mock_elser.return_value = [
                        {'text': 'ELSER result', 'metadata': {'chunk_id': '2'}, 
                         'score': 7.0, 'retrieval_method': 'elser'}
                    ]
                    mock_dense.return_value = [
                        {'text': 'Dense result', 'metadata': {'chunk_id': '3'}, 
                         'score': 0.9, 'retrieval_method': 'dense'}
                    ]
                    
                    results = retriever.hybrid_search("test query", top_k=2)
                    
                    assert len(results) <= 2  # Respects top_k
                    assert all('rrf_score' in r for r in results)
                    
                    # Verify all search methods were called
                    mock_bm25.assert_called_once()
                    mock_elser.assert_called_once()
                    mock_dense.assert_called_once()
    
    def test_retrieve_with_modes(self, retriever):
        """Test retrieve function with different modes"""
        with patch.object(retriever, 'elser_search') as mock_elser:
            with patch.object(retriever, 'hybrid_search') as mock_hybrid:
                
                # Test ELSER-only mode
                retriever.retrieve("query", mode="elser_only")
                mock_elser.assert_called_once()
                
                # Test hybrid mode
                retriever.retrieve("query", mode="hybrid")
                mock_hybrid.assert_called_once()
    
    def test_empty_query_results(self, retriever):
        """Test handling of empty search results"""
        retriever.es.search.return_value = {'hits': {'hits': []}}
        
        results = retriever.bm25_search("nonexistent query")
        assert len(results) == 0
    
    def test_search_error_handling(self, retriever):
        """Test error handling in search methods"""
        retriever.es.search.side_effect = Exception("Elasticsearch error")
        
        results = retriever.bm25_search("error query")
        assert len(results) == 0  # Should return empty list on error


if __name__ == "__main__":
    pytest.main([__file__, "-v"])