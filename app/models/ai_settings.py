from sqlalchemy import Column, Integer, String, Boolean, JSON
from app.database import Base

class AISettings(Base):
    __tablename__ = "ai_settings"

    id = Column(Integer, primary_key=True, index=True)
    provider_name = Column(String, unique=True, index=True) # gemini, chatgpt, deepseek, huggingface
    api_key = Column(String, nullable=True)
    is_active = Column(Boolean, default=False)
    is_fallback = Column(Boolean, default=False)
    config = Column(JSON, nullable=True) # For additional settings like model_name, temperature
