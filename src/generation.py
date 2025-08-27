# src/generation.py
# LLM answer generation using open-source models

import logging
from typing import List, Dict, Optional
import requests
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from .config import Config
from .guardrails import Guardrails

# Set up logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Generate answers using open-source LLMs"""
    
    def __init__(self):
        """Initialize the answer generator with LLM"""
        self.guardrails = Guardrails()
        
        if Config.USE_OLLAMA:
            # Use Ollama for model serving
            self.use_ollama = True
            self.ollama_url = Config.OLLAMA_BASE_URL
            logger.info("Using Ollama for LLM inference")
        else:
            # Use Hugging Face transformers
            self.use_ollama = False
            self._load_huggingface_model()
    
    def _load_huggingface_model(self):
        """Load model from Hugging Face"""
        try:
            logger.info(f"Loading model: {Config.LLM_MODEL_NAME}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(Config.LLM_MODEL_NAME)
            
            # Load model with 8-bit quantization for memory efficiency
            self.model = AutoModelForCausalLM.from_pretrained(
                Config.LLM_MODEL_NAME,
                load_in_8bit=True,
                device_map="auto",
                torch_dtype=torch.float16
            )
            
            # Create pipeline
            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=Config.MAX_RESPONSE_LENGTH,
                do_sample=True,
                temperature=0.7,
                top_p=0.95
            )
            
            logger.info("Model loaded successfully")
        
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            logger.info("Falling back to Ollama")
            self.use_ollama = True
            self.ollama_url = Config.OLLAMA_BASE_URL
    
    def construct_prompt(self, question: str, context: List[Dict]) -> str:
        """
        Construct prompt for the LLM with question and retrieved context
        
        Args:
            question: User's question
            context: List of retrieved documents
        
        Returns:
            Formatted prompt string
        """
        # Format context from retrieved documents
        context_text = ""
        for idx, doc in enumerate(context, 1):
            context_text += f"\nDocument {idx}:\n"
            context_text += f"Source: {doc['metadata']['filename']}\n"
            context_text += f"Content: {doc['text']}\n"
            context_text += "-" * 50
        
        # Construct the prompt
        prompt = f"""You are a helpful assistant that answers questions based solely on the provided context.
        
Instructions:
1. Answer the question using ONLY the information from the provided documents
2. If the documents don't contain enough information to answer the question, say "I don't know"
3. Include specific references to source documents when answering
4. Be concise and factual
5. Do not make up information not present in the context

Context Documents:
{context_text}

Question: {question}

Answer: """
        
        return prompt
    
    def generate_with_ollama(self, prompt: str) -> str:
        """
        Generate answer using Ollama API
        
        Args:
            prompt: Formatted prompt
        
        Returns:
            Generated answer
        """
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": "mistral",
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "max_tokens": Config.MAX_RESPONSE_LENGTH
                    }
                }
            )
            
            if response.status_code == 200:
                return response.json().get("response", "")
            else:
                logger.error(f"Ollama API error: {response.status_code}")
                return "Error generating response"
        
        except Exception as e:
            logger.error(f"Error with Ollama: {str(e)}")
            return "Error generating response"
    
    def generate_with_huggingface(self, prompt: str) -> str:
        """
        Generate answer using Hugging Face model
        
        Args:
            prompt: Formatted prompt
        
        Returns:
            Generated answer
        """
        try:
            # Generate response
            outputs = self.pipe(prompt)
            
            # Extract generated text
            generated_text = outputs[0]['generated_text']
            
            # Remove the prompt from the output
            answer = generated_text[len(prompt):].strip()
            
            return answer
        
        except Exception as e:
            logger.error(f"Error generating with Hugging Face: {str(e)}")
            return "Error generating response"
    
    def format_answer_with_citations(self, answer: str, context: List[Dict]) -> Dict:
        """
        Format the answer with proper citations
        
        Args:
            answer: Generated answer
            context: Retrieved documents used for generation
        
        Returns:
            Dictionary with answer and citations
        """
        citations = []
        
        for doc in context:
            citation = {
                'title': doc['metadata']['filename'],
                'url': doc['metadata']['drive_url'],
                'snippet': doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text']
            }
            citations.append(citation)
        
        return {
            'answer': answer,
            'citations': citations
        }
    
    def generate_answer(self, question: str, context: List[Dict]) -> Dict:
        """
        Main function to generate answer with guardrails and citations
        
        Args:
            question: User's question
            context: Retrieved documents
        
        Returns:
            Dictionary with answer, citations, and metadata
        """
        # Apply guardrails to the question
        is_safe, safety_message = self.guardrails.check_query_safety(question)
        if not is_safe:
            return {
                'answer': safety_message,
                'citations': [],
                'safe': False
            }
        
        # Check if we have sufficient context
        if not context:
            return {
                'answer': "I don't know. No relevant documents were found to answer your question.",
                'citations': [],
                'grounded': False
            }
        
        # Construct prompt
        prompt = self.construct_prompt(question, context)
        
        # Generate answer
        if self.use_ollama:
            raw_answer = self.generate_with_ollama(prompt)
        else:
            raw_answer = self.generate_with_huggingface(prompt)
        
        # Apply guardrails to the answer
        grounded_answer = self.guardrails.ensure_grounding(raw_answer, context)
        
        # Format answer with citations
        result = self.format_answer_with_citations(grounded_answer, context)
        result['safe'] = True
        result['grounded'] = True
        
        return result
    
    def check_confidence(self, answer: str, context: List[Dict]) -> float:
        """
        Calculate confidence score for the generated answer
        
        Args:
            answer: Generated answer
            context: Retrieved documents
        
        Returns:
            Confidence score between 0 and 1
        """
        # Simple confidence based on context availability and answer quality
        if "I don't know" in answer:
            return 0.0
        
        if not context:
            return 0.0
        
        # Check if answer references the documents
        confidence = 0.5  # Base confidence
        
        # Increase confidence if answer mentions source documents
        for doc in context:
            if doc['metadata']['filename'].lower() in answer.lower():
                confidence += 0.1
        
        # Cap at 1.0
        return min(confidence, 1.0)