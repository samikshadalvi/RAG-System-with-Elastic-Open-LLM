# src/ingestion.py
# PDF ingestion from Google Drive

import io
import logging
from typing import List, Dict
import PyPDF2
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import pickle
import os
from transformers import AutoTokenizer

from .config import Config

# Set up logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)

# Google Drive API scope
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']


class PDFIngestion:
    """Handle PDF ingestion from Google Drive"""
    
    def __init__(self):
        """Initialize the PDF ingestion handler"""
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.service = self._authenticate_google_drive()
    
    def _authenticate_google_drive(self):
        """
        Authenticate with Google Drive API
        Returns: Google Drive service object
        """
        creds = None
        
        # Token file stores the user's access and refresh tokens
        if os.path.exists('token.pickle'):
            with open('token.pickle', 'rb') as token:
                creds = pickle.load(token)
        
        # If there are no (valid) credentials available, let the user log in
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    Config.GOOGLE_CREDENTIALS_PATH, SCOPES)
                creds = flow.run_local_server(port=0)
            
            # Save the credentials for the next run
            with open('token.pickle', 'wb') as token:
                pickle.dump(creds, token)
        
        service = build('drive', 'v3', credentials=creds)
        return service
    
    def list_pdfs_in_folder(self, folder_id: str = None) -> List[Dict]:
        """
        List all PDF files in the specified Google Drive folder
        
        Args:
            folder_id: Google Drive folder ID (uses config if not provided)
        
        Returns:
            List of file metadata dictionaries
        """
        folder_id = folder_id or Config.GOOGLE_DRIVE_FOLDER_ID
        
        try:
            # Query for PDF files in the specified folder
            query = f"'{folder_id}' in parents and mimeType='application/pdf'"
            results = self.service.files().list(
                q=query,
                fields="files(id, name, webViewLink)"
            ).execute()
            
            files = results.get('files', [])
            logger.info(f"Found {len(files)} PDF files in folder")
            return files
        
        except Exception as e:
            logger.error(f"Error listing files: {str(e)}")
            return []
    
    def download_pdf(self, file_id: str) -> bytes:
        """
        Download a PDF file from Google Drive
        
        Args:
            file_id: Google Drive file ID
        
        Returns:
            PDF file content as bytes
        """
        try:
            request = self.service.files().get_media(fileId=file_id)
            file_content = io.BytesIO()
            downloader = MediaIoBaseDownload(file_content, request)
            
            done = False
            while not done:
                status, done = downloader.next_chunk()
                logger.debug(f"Download {int(status.progress() * 100)}%")
            
            return file_content.getvalue()
        
        except Exception as e:
            logger.error(f"Error downloading file {file_id}: {str(e)}")
            return None
    
    def extract_text_from_pdf(self, pdf_content: bytes) -> str:
        """
        Extract text from PDF content
        
        Args:
            pdf_content: PDF file content as bytes
        
        Returns:
            Extracted text from the PDF
        """
        try:
            pdf_file = io.BytesIO(pdf_content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            text = ""
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"
            
            return text.strip()
        
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {str(e)}")
            return ""
    
    def chunk_text(self, text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
        """
        Split text into chunks with overlap
        
        Args:
            text: Text to chunk
            chunk_size: Size of each chunk in tokens
            overlap: Number of overlapping tokens between chunks
        
        Returns:
            List of text chunks
        """
        chunk_size = chunk_size or Config.CHUNK_SIZE
        overlap = overlap or Config.CHUNK_OVERLAP
        
        # Tokenize the text
        tokens = self.tokenizer.encode(text, truncation=False)
        
        chunks = []
        start = 0
        
        while start < len(tokens):
            # Define the end of the current chunk
            end = min(start + chunk_size, len(tokens))
            
            # Get the chunk tokens and decode back to text
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            
            chunks.append(chunk_text)
            
            # Move to the next chunk with overlap
            start += chunk_size - overlap
            
            # Break if we've reached the end
            if end >= len(tokens):
                break
        
        return chunks
    
    def process_documents(self, folder_id: str = None) -> List[Dict]:
        """
        Process all PDFs in the Google Drive folder
        
        Args:
            folder_id: Google Drive folder ID
        
        Returns:
            List of processed document chunks with metadata
        """
        folder_id = folder_id or Config.GOOGLE_DRIVE_FOLDER_ID
        
        # Get list of PDFs
        pdf_files = self.list_pdfs_in_folder(folder_id)
        
        all_chunks = []
        
        for pdf_file in pdf_files:
            logger.info(f"Processing {pdf_file['name']}")
            
            # Download PDF
            pdf_content = self.download_pdf(pdf_file['id'])
            if not pdf_content:
                continue
            
            # Extract text
            text = self.extract_text_from_pdf(pdf_content)
            if not text:
                logger.warning(f"No text extracted from {pdf_file['name']}")
                continue
            
            # Create chunks
            chunks = self.chunk_text(text)
            
            # Add metadata to each chunk
            for idx, chunk in enumerate(chunks):
                chunk_data = {
                    'text': chunk,
                    'metadata': {
                        'filename': pdf_file['name'],
                        'drive_url': pdf_file.get('webViewLink', ''),
                        'chunk_id': f"{pdf_file['id']}_{idx}",
                        'chunk_index': idx,
                        'total_chunks': len(chunks)
                    }
                }
                all_chunks.append(chunk_data)
        
        logger.info(f"Processed {len(all_chunks)} chunks from {len(pdf_files)} documents")
        return all_chunks