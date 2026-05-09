from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Enum, Boolean
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from app.database import Base
import enum

class DocumentStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class DocumentScope(str, enum.Enum):
    INTERNAL = "internal"   # Chỉ nhân viên đã xác thực, phục vụ trang /internal
    PUBLIC = "public"       # Công khai, phục vụ chatbot website (external)

class DocumentCategory(str, enum.Enum):
    HR = "hr"                   # Nhân sự & HR
    LEGAL = "legal"             # Pháp lý & Hợp đồng
    PROCESS = "process"         # Quy trình nội bộ
    FINANCE = "finance"         # Báo cáo & Tài chính
    SOP = "sop"                 # Chính sách & SOP
    PUBLIC_FAQ = "public-faq"   # FAQ công khai (external)
    OTHER = "other"             # Khác

class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    original_name = Column(String)                          # Tên gốc người dùng đặt (nếu khác filename)
    type = Column(String)                                   # pdf, docx, txt, xlsx
    category = Column(String, default=DocumentCategory.OTHER)
    scope = Column(String, default=DocumentScope.INTERNAL)  # internal | public
    description = Column(Text, nullable=True)               # Mô tả tùy chọn
    uploaded_by = Column(String)
    file_size = Column(Integer, default=0)                  # bytes
    status = Column(Enum(DocumentStatus), default=DocumentStatus.PENDING)
    error_message = Column(Text, nullable=True)             # Lý do lỗi khi FAILED
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"))
    content = Column(Text)
    scope = Column(String, default="internal") # Denormalized for faster search
    embedding = Column(Vector(768)) # Gemini text-embedding-004 size
    chunk_index = Column(Integer)
    
    document = relationship("Document", back_populates="chunks")

class ChatThread(Base):
    __tablename__ = "chat_threads"

    id = Column(String, primary_key=True) # UUID v4
    user_id = Column(String, index=True) # portal_user_id or session_id
    title = Column(String)
    scope = Column(String) # public or internal
    is_deleted = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    messages = relationship("ChatMessage", back_populates="thread", cascade="all, delete-orphan")

class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, ForeignKey("chat_threads.id"))
    role = Column(String) # user or model
    content = Column(Text)
    sources = Column(Text, default="[]") # JSON array of source filenames
    tokens_used = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    thread = relationship("ChatThread", back_populates="messages")

class MessageFeedback(Base):
    __tablename__ = "message_feedback"

    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey("chat_messages.id"))
    user_id = Column(String, index=True)
    rating = Column(Integer) # 1 = helpful, -1 = not helpful
    note = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class ThreadShare(Base):
    __tablename__ = "thread_shares"

    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, ForeignKey("chat_threads.id"))
    share_token = Column(String, unique=True, index=True)
    created_by = Column(String)
    expires_at = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
