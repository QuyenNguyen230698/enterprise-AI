from pydantic import BaseModel, field_validator
from typing import Optional
from datetime import datetime
from app.models.document import DocumentStatus, DocumentScope, DocumentCategory

VALID_SCOPES = {s.value for s in DocumentScope}
VALID_CATEGORIES = {c.value for c in DocumentCategory}

class DocumentBase(BaseModel):
    category: str = DocumentCategory.OTHER
    scope: str = DocumentScope.INTERNAL
    description: Optional[str] = None

    @field_validator("scope")
    @classmethod
    def validate_scope(cls, v: str) -> str:
        if v not in VALID_SCOPES:
            raise ValueError(f"scope phải là một trong: {', '.join(VALID_SCOPES)}")
        return v

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str) -> str:
        if v not in VALID_CATEGORIES:
            raise ValueError(f"category phải là một trong: {', '.join(VALID_CATEGORIES)}")
        return v

class DocumentCreate(DocumentBase):
    pass

class DocumentResponse(BaseModel):
    """Read-only response — no scope/category validation so DB values like 'admin-only' pass through."""
    category: str = DocumentCategory.OTHER
    scope: str = DocumentScope.INTERNAL
    description: Optional[str] = None
    id: int
    filename: str
    original_name: Optional[str] = None
    type: str
    status: DocumentStatus
    uploaded_by: str
    file_size: int = 0
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True

class DocumentStatusResponse(BaseModel):
    id: int
    status: DocumentStatus
    error_message: Optional[str] = None

    class Config:
        from_attributes = True

class ScopeInfo(BaseModel):
    """Metadata mô tả scope để FE hiển thị"""
    value: str
    label: str
    description: str
    color: str  # tailwind color token

class CategoryInfo(BaseModel):
    value: str
    label: str
    scope: str  # scope mà category này thuộc về

class UploadMetadata(BaseModel):
    """Response metadata trả về sau upload thành công"""
    document: DocumentResponse
    scope_label: str
    category_label: str
    message: str
