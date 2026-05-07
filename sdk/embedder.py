"""Embedding generation for learnings using OpenAI or local models."""

import os
from typing import List, Optional

import openai


class Embedder:
    """Generates embeddings for learning records."""
    
    def __init__(self, model: str = "text-embedding-3-small", use_ollama: bool = False):
        """
        Initialize the embedder.
        
        Args:
            model: Model to use for embeddings
            use_ollama: If True, use Ollama local model instead of OpenAI
        """
        self.model = model
        self.use_ollama = use_ollama
        
        if not self.use_ollama:
            self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            # Ollama typically runs on localhost:11434
            ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            self.ollama_url = f"{ollama_host}/api/embeddings"
    
    def embed_text(self, text: str) -> Optional[List[float]]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding, or None if failed
        """
        try:
            if self.use_ollama:
                return self._embed_ollama(text)
            else:
                return self._embed_openai(text)
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None
    
    def _embed_openai(self, text: str) -> List[float]:
        """Generate embedding using OpenAI API."""
        response = self.openai_client.embeddings.create(
            model=self.model,
            input=text,
        )
        return response.data[0].embedding
    
    def _embed_ollama(self, text: str) -> List[float]:
        """Generate embedding using Ollama local model."""
        import requests
        
        response = requests.post(
            self.ollama_url,
            json={
                "model": "nomic-embed-text",
                "prompt": text,
            },
        )
        response.raise_for_status()
        return response.json()["embedding"]
    
    def embed_learning(self, learning_text: str, what_worked: List[str], 
                       what_failed: List[str], reusable_skill: Optional[str]) -> Optional[List[float]]:
        """
        Generate embedding for a complete learning record.
        
        Combines all learning fields into a single text for embedding.
        
        Args:
            learning_text: Root cause or main learning text
            what_worked: List of things that worked
            what_failed: List of things that failed
            reusable_skill: Optional reusable skill description
            
        Returns:
            Embedding vector or None if failed
        """
        # Combine all fields into a coherent text for embedding
        parts = []
        
        if learning_text:
            parts.append(f"Root cause: {learning_text}")
        
        if what_worked:
            parts.append("What worked: " + "; ".join(what_worked))
        
        if what_failed:
            parts.append("What failed: " + "; ".join(what_failed))
        
        if reusable_skill:
            parts.append(f"Reusable skill: {reusable_skill}")
        
        combined_text = ". ".join(parts)
        return self.embed_text(combined_text)


def get_embedding(text: str) -> Optional[List[float]]:
    """Convenience function to get an embedding for text."""
    embedder = Embedder()
    return embedder.embed_text(text)
