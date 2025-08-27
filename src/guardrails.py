# src/guardrails.py
# Guardrails for safe and grounded responses

import re
import logging
from typing import List, Dict, Tuple

from .config import Config

# Set up logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)


class Guardrails:
    """Implement safety and grounding guardrails for the RAG system"""
    
    def __init__(self):
        """Initialize guardrails with safety patterns"""
        # Define unsafe content patterns
        self.unsafe_patterns = [
            r'\b(hack|exploit|attack|malware|virus)\b',
            r'\b(harm|hurt|kill|suicide|violence)\b',
            r'\b(hate|racist|sexist|discriminat)\b',
            r'\b(illegal|crime|steal|fraud)\b'
        ]
        
        # Define off-topic patterns (customize based on your document domain)
        self.off_topic_keywords = [
            'entertainment', 'celebrity', 'gossip', 'sports', 'games'
        ]
        
        # Compile regex patterns
        self.unsafe_regex = [re.compile(pattern, re.IGNORECASE) 
                             for pattern in self.unsafe_patterns]
    
    def check_query_safety(self, query: str) -> Tuple[bool, str]:
        """
        Check if the user query is safe to process
        
        Args:
            query: User's question
        
        Returns:
            Tuple of (is_safe, message)
        """
        # Check for unsafe content
        for pattern in self.unsafe_regex:
            if pattern.search(query):
                logger.warning(f"Unsafe query detected: {query}")
                return False, "I cannot process queries related to harmful, illegal, or inappropriate content."
        
        # Check query length
        if len(query) > 1000:
            return False, "Query is too long. Please keep your question under 1000 characters."
        
        # Check for empty query
        if not query or query.strip() == "":
            return False, "Please provide a valid question."
        
        return True, "Query is safe"
    
    def check_off_topic(self, query: str, context: List[Dict]) -> bool:
        """
        Check if the query is off-topic based on available documents
        
        Args:
            query: User's question
            context: Retrieved documents
        
        Returns:
            True if query appears off-topic
        """
        query_lower = query.lower()
        
        # Check for obvious off-topic keywords
        for keyword in self.off_topic_keywords:
            if keyword in query_lower:
                # Check if any retrieved documents are relevant
                if not context or len(context) == 0:
                    return True
                
                # Check if retrieved documents have very low relevance scores
                avg_score = sum(doc.get('score', 0) for doc in context) / len(context)
                if avg_score < Config.CONFIDENCE_THRESHOLD:
                    return True
        
        return False
    
    def ensure_grounding(self, answer: str, context: List[Dict]) -> str:
        """
        Ensure the answer is grounded in the retrieved documents
        
        Args:
            answer: Generated answer
            context: Retrieved documents
        
        Returns:
            Grounded answer or fallback message
        """
        # If answer admits lack of knowledge, return as is
        if "I don't know" in answer or "insufficient information" in answer.lower():
            return answer
        
        # Check if answer is reasonably grounded
        # Simple check: does the answer contain information from context?
        context_text = " ".join([doc['text'] for doc in context])
        
        # Extract key terms from answer
        answer_terms = set(answer.lower().split())
        context_terms = set(context_text.lower().split())
        
        # Calculate overlap
        overlap = answer_terms.intersection(context_terms)
        overlap_ratio = len(overlap) / len(answer_terms) if answer_terms else 0
        
        # If overlap is too low, the answer might be hallucinated
        if overlap_ratio < 0.2:  # Less than 20% overlap
            logger.warning("Answer appears to be not well grounded in context")
            return "I don't have sufficient information in the provided documents to answer this question accurately."
        
        return answer
    
    def filter_sensitive_info(self, text: str) -> str:
        """
        Filter out sensitive information from text
        
        Args:
            text: Text to filter
        
        Returns:
            Filtered text
        """
        # Pattern for common sensitive data
        sensitive_patterns = [
            (r'\b\d{3}-\d{2}-\d{4}\b', '[SSN_REMOVED]'),  # SSN
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL_REMOVED]'),  # Email
            (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[CARD_REMOVED]'),  # Credit card
            (r'\b\d{10,}\b', '[PHONE_REMOVED]')  # Phone numbers
        ]
        
        filtered_text = text
        for pattern, replacement in sensitive_patterns:
            filtered_text = re.sub(pattern, replacement, filtered_text)
        
        return filtered_text
    
    def validate_response(self, response: Dict) -> Dict:
        """
        Final validation of the complete response
        
        Args:
            response: Complete response dictionary
        
        Returns:
            Validated response
        """
        # Ensure response has required fields
        required_fields = ['answer', 'citations']
        for field in required_fields:
            if field not in response:
                response[field] = [] if field == 'citations' else "Error generating response"
        
        # Filter sensitive information from answer
        response['answer'] = self.filter_sensitive_info(response['answer'])
        
        # Limit answer length
        if len(response['answer']) > Config.MAX_RESPONSE_LENGTH * 4:  # Character limit
            response['answer'] = response['answer'][:Config.MAX_RESPONSE_LENGTH * 4] + "..."
        
        # Ensure citations are properly formatted
        for citation in response.get('citations', []):
            if 'snippet' in citation:
                citation['snippet'] = self.filter_sensitive_info(citation['snippet'])
        
        return response
    
    def check_response_quality(self, response: str) -> bool:
        """
        Check if the response meets quality standards
        
        Args:
            response: Generated response
        
        Returns:
            True if response meets quality standards
        """
        # Check minimum length
        if len(response.strip()) < 10:
            return False
        
        # Check for repetitive text
        words = response.split()
        if len(words) > 10:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:  # Too repetitive
                return False
        
        # Check for common error patterns
        error_patterns = [
            'error generating',
            'failed to',
            'exception',
            'null',
            'undefined'
        ]
        
        response_lower = response.lower()
        for pattern in error_patterns:
            if pattern in response_lower:
                return False
        
        return True