"""Base AI Provider Interface"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List


class ProviderError(Exception):
    def __init__(self, message: str, code: str = None, retry_after: int = None):
        self.message = message
        self.code = code
        self.retry_after = retry_after
        super().__init__(self.message)

class AIProvider(ABC):
    """Abstract base class for AI providers"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    @abstractmethod
    async def evaluate(self, jd_text: str, cv_text: str, criteria: list[str] = None, custom_prompt: str = None) -> Dict[str, Any]:
        """Evaluate CV against JD and return structured result."""
        pass
    
    @abstractmethod
    async def generate_chat_stream(self, prompt: str, context: str, history: List[Dict[str, str]]):
        """Yield response tokens for SSE streaming."""
        pass

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding vector for text."""
        pass

    @abstractmethod
    def test_connection(self) -> bool:
        """Test if provider is accessible"""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name"""
        pass

