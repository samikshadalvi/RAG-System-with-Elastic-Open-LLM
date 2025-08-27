# src/utils.py
# Utility functions for the RAG system

import os
import json
import logging
import hashlib
from typing import Dict, List, Any, Optional
from datetime import datetime
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_text_hash(text: str) -> str:
    """
    Calculate SHA256 hash of text for deduplication
    
    Args:
        text: Input text
    
    Returns:
        Hexadecimal hash string
    """
    return hashlib.sha256(text.encode()).hexdigest()


def clean_text(text: str) -> str:
    """
    Clean and normalize text
    
    Args:
        text: Raw text
    
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)]', '', text)
    
    # Trim whitespace
    text = text.strip()
    
    return text


def validate_pdf_file(filename: str) -> bool:
    """
    Validate if file is a PDF
    
    Args:
        filename: Name of the file
    
    Returns:
        True if valid PDF filename
    """
    return filename.lower().endswith('.pdf')


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format
    
    Args:
        size_bytes: Size in bytes
    
    Returns:
        Formatted size string
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text (rough approximation)
    
    Args:
        text: Input text
    
    Returns:
        Estimated token count
    """
    # Rough estimation: 1 token ≈ 4 characters
    return len(text) // 4


def create_document_id(filename: str, chunk_index: int) -> str:
    """
    Create unique document ID
    
    Args:
        filename: Source filename
        chunk_index: Index of chunk
    
    Returns:
        Unique document ID
    """
    file_hash = hashlib.md5(filename.encode()).hexdigest()[:8]
    return f"{file_hash}_{chunk_index}"


def merge_overlapping_chunks(chunks: List[Dict], threshold: float = 0.8) -> List[Dict]:
    """
    Merge chunks with high overlap
    
    Args:
        chunks: List of chunk dictionaries
        threshold: Overlap threshold for merging
    
    Returns:
        List of merged chunks
    """
    if not chunks:
        return chunks
    
    merged = []
    current = chunks[0]
    
    for next_chunk in chunks[1:]:
        # Calculate overlap
        current_text = current['text']
        next_text = next_chunk['text']
        
        overlap = calculate_overlap(current_text, next_text)
        
        if overlap < threshold:
            merged.append(current)
            current = next_chunk
        else:
            # Merge chunks
            current['text'] = merge_texts(current_text, next_text)
    
    merged.append(current)
    return merged


def calculate_overlap(text1: str, text2: str) -> float:
    """
    Calculate overlap ratio between two texts
    
    Args:
        text1: First text
        text2: Second text
    
    Returns:
        Overlap ratio (0-1)
    """
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1 & words2
    union = words1 | words2
    
    return len(intersection) / len(union) if union else 0.0


def merge_texts(text1: str, text2: str) -> str:
    """
    Merge two overlapping texts intelligently
    
    Args:
        text1: First text
        text2: Second text
    
    Returns:
        Merged text
    """
    # Simple merge: find overlap and combine
    words1 = text1.split()
    words2 = text2.split()
    
    # Find overlap at the end of text1 and beginning of text2
    overlap_size = 0
    for i in range(1, min(len(words1), len(words2))):
        if words1[-i:] == words2[:i]:
            overlap_size = i
    
    if overlap_size > 0:
        # Merge with overlap removed
        return ' '.join(words1 + words2[overlap_size:])
    else:
        # No overlap, just concatenate
        return text1 + ' ' + text2


def save_metadata(metadata: Dict, filepath: str = "metadata.json"):
    """
    Save metadata to JSON file
    
    Args:
        metadata: Metadata dictionary
        filepath: Path to save file
    """
    try:
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"Metadata saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving metadata: {str(e)}")


def load_metadata(filepath: str = "metadata.json") -> Dict:
    """
    Load metadata from JSON file
    
    Args:
        filepath: Path to metadata file
    
    Returns:
        Metadata dictionary
    """
    try:
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                return json.load(f)
        else:
            logger.warning(f"Metadata file {filepath} not found")
            return {}
    except Exception as e:
        logger.error(f"Error loading metadata: {str(e)}")
        return {}


def get_timestamp() -> str:
    """
    Get current timestamp string
    
    Returns:
        ISO format timestamp
    """
    return datetime.now().isoformat()


def validate_google_drive_url(url: str) -> bool:
    """
    Validate Google Drive URL format
    
    Args:
        url: URL to validate
    
    Returns:
        True if valid Google Drive URL
    """
    patterns = [
        r'https://drive\.google\.com/.*',
        r'https://docs\.google\.com/.*'
    ]
    
    for pattern in patterns:
        if re.match(pattern, url):
            return True
    return False


def extract_folder_id_from_url(url: str) -> Optional[str]:
    """
    Extract Google Drive folder ID from URL
    
    Args:
        url: Google Drive folder URL
    
    Returns:
        Folder ID or None
    """
    # Pattern for folder URLs
    pattern = r'https://drive\.google\.com/drive/folders/([a-zA-Z0-9-_]+)'
    match = re.match(pattern, url)
    
    if match:
        return match.group(1)
    return None


def create_summary(text: str, max_length: int = 200) -> str:
    """
    Create a summary/snippet of text
    
    Args:
        text: Full text
        max_length: Maximum length of summary
    
    Returns:
        Text summary
    """
    if len(text) <= max_length:
        return text
    
    # Try to cut at sentence boundary
    truncated = text[:max_length]
    last_period = truncated.rfind('.')
    
    if last_period > max_length * 0.8:  # If period is reasonably close to end
        return truncated[:last_period + 1]
    else:
        return truncated + "..."


def batch_process(items: List[Any], batch_size: int = 10) -> List[List[Any]]:
    """
    Split items into batches for processing
    
    Args:
        items: List of items to batch
        batch_size: Size of each batch
    
    Returns:
        List of batches
    """
    batches = []
    for i in range(0, len(items), batch_size):
        batches.append(items[i:i + batch_size])
    return batches


def safe_json_parse(json_str: str) -> Optional[Dict]:
    """
    Safely parse JSON string
    
    Args:
        json_str: JSON string
    
    Returns:
        Parsed dictionary or None
    """
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error: {str(e)}")
        return None


def normalize_score(score: float, min_val: float = 0, max_val: float = 10) -> float:
    """
    Normalize score to 0-1 range
    
    Args:
        score: Raw score
        min_val: Minimum possible value
        max_val: Maximum possible value
    
    Returns:
        Normalized score (0-1)
    """
    if max_val == min_val:
        return 0.5
    
    normalized = (score - min_val) / (max_val - min_val)
    return max(0, min(1, normalized))  # Clamp to [0, 1]


def get_file_extension(filename: str) -> str:
    """
    Get file extension
    
    Args:
        filename: File name
    
    Returns:
        File extension (lowercase)
    """
    _, ext = os.path.splitext(filename)
    return ext.lower()


def create_cache_key(query: str, mode: str, top_k: int) -> str:
    """
    Create cache key for query results
    
    Args:
        query: Search query
        mode: Retrieval mode
        top_k: Number of results
    
    Returns:
        Cache key string
    """
    key_data = f"{query}_{mode}_{top_k}"
    return hashlib.md5(key_data.encode()).hexdigest()