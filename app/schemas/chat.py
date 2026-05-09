from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None
    scope: str = "public"           # public or internal
    stream: bool = True
    provider: Optional[str] = None  # None=auto-fallback | "gemini" | "huggingface" | "peb"

class ChatResponse(BaseModel):
    message: str
    conversation_id: Optional[int] = None
    sources: Optional[List[Dict[str, Any]]] = None

class ConversationResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    
    class Config:
        from_attributes = True

class MessageResponse(BaseModel):
    id: int
    role: str
    content: str
    sources: Optional[List[Dict[str, Any]]] = None
    created_at: datetime

    class Config:
        from_attributes = True
