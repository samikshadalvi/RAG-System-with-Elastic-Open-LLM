# tests/test_ingestion.py
# Unit tests for PDF ingestion module

import pytest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion import PDFIngestion
from unittest.mock import Mock, patch, MagicMock


class TestPDFIngestion:
    """Test cases for PDF ingestion functionality"""
    
    @pytest.fixture
    def ingestion(self):
        """Create PDFIngestion instance with mocked Google Drive"""
        with patch('src.ingestion.PDFIngestion._authenticate_google_drive'):
            ingestion = PDFIngestion()
            ingestion.service = Mock()
            return ingestion
    
    def test_chunk_text_basic(self, ingestion):
        """Test basic text chunking functionality"""
        text = "This is a test document. " * 50  # Create text with ~50 words
        chunks = ingestion.chunk_text(text, chunk_size=50, overlap=10)
        
        assert len(chunks) > 1
        assert all(isinstance(chunk, str) for chunk in chunks)
        assert all(len(chunk) > 0 for chunk in chunks)
    
    def test_chunk_text_with_overlap(self, ingestion):
        """Test that chunks have proper overlap"""
        text = "Word1 Word2 Word3 Word4 Word5 Word6 Word7 Word8 Word9 Word10 " * 10
        chunks = ingestion.chunk_text(text, chunk_size=30, overlap=10)
        
        # Verify chunks exist
        assert len(chunks) > 1
        
        # Check that consecutive chunks have some overlap
        for i in range(len(chunks) - 1):
            # Some words from end of chunk[i] should appear at start of chunk[i+1]
            chunk1_words = chunks[i].split()[-5:]  # Last 5 words
            chunk2_words = chunks[i+1].split()[:5]  # First 5 words
            
            # There should be some common words due to overlap
            common = set(chunk1_words) & set(chunk2_words)
            assert len(common) > 0 or len(chunk1_words) < 5
    
    def test_list_pdfs_in_folder(self, ingestion):
        """Test listing PDFs from Google Drive folder"""
        # Mock the Google Drive API response
        mock_files = [
            {'id': '1', 'name': 'doc1.pdf', 'webViewLink': 'http://link1'},
            {'id': '2', 'name': 'doc2.pdf', 'webViewLink': 'http://link2'}
        ]
        
        ingestion.service.files().list.return_value.execute.return_value = {
            'files': mock_files
        }
        
        files = ingestion.list_pdfs_in_folder('test_folder_id')
        
        assert len(files) == 2
        assert files[0]['name'] == 'doc1.pdf'
        assert files[1]['name'] == 'doc2.pdf'
    
    def test_extract_text_from_pdf(self, ingestion):
        """Test PDF text extraction"""
        # Create a simple mock PDF content
        mock_pdf_content = b'%PDF-1.4\n...'  # Simplified PDF bytes
        
        with patch('PyPDF2.PdfReader') as mock_reader:
            # Mock the PDF reader
            mock_page = Mock()
            mock_page.extract_text.return_value = "Sample PDF text content"
            mock_reader.return_value.pages = [mock_page]
            
            text = ingestion.extract_text_from_pdf(mock_pdf_content)
            
            assert text == "Sample PDF text content"
            assert isinstance(text, str)
    
    def test_process_documents_integration(self, ingestion):
        """Test the complete document processing pipeline"""
        # Mock Google Drive files
        mock_files = [
            {'id': '1', 'name': 'test.pdf', 'webViewLink': 'http://link'}
        ]
        
        ingestion.service.files().list.return_value.execute.return_value = {
            'files': mock_files
        }
        
        # Mock PDF download
        mock_pdf_content = b'%PDF-1.4\n...'
        with patch.object(ingestion, 'download_pdf', return_value=mock_pdf_content):
            # Mock PDF text extraction
            with patch.object(ingestion, 'extract_text_from_pdf', 
                            return_value="This is test content " * 100):
                
                chunks = ingestion.process_documents('test_folder')
                
                assert len(chunks) > 0
                assert all('text' in chunk for chunk in chunks)
                assert all('metadata' in chunk for chunk in chunks)
                assert chunks[0]['metadata']['filename'] == 'test.pdf'
    
    def test_empty_folder_handling(self, ingestion):
        """Test handling of empty Google Drive folder"""
        ingestion.service.files().list.return_value.execute.return_value = {
            'files': []
        }
        
        files = ingestion.list_pdfs_in_folder('empty_folder')
        assert len(files) == 0
    
    def test_download_pdf_error_handling(self, ingestion):
        """Test error handling in PDF download"""
        ingestion.service.files().get_media.side_effect = Exception("Download failed")
        
        result = ingestion.download_pdf('invalid_id')
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])