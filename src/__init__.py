# src/__init__.py
"""
RAG System Source Package
Retrieval-Augmented Generation with Elasticsearch and Open LLMs
"""

__version__ = "1.0.0"
__author__ = "RAG System Team"

# Import main modules for easier access
from .config import Config
from .ingestion import PDFIngestion
from .indexing import ElasticIndexer
from .retrieval import DocumentRetriever
from .generation import AnswerGenerator
from .guardrails import Guardrails

__all__ = [
    "Config",
    "PDFIngestion", 
    "ElasticIndexer",
    "DocumentRetriever",
    "AnswerGenerator",
    "Guardrails"
]



