from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, BackgroundTasks, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from typing import List, Optional
import os
import re
import secrets
import time

from app.api.dependencies import get_database_session, get_current_admin, get_current_chat_user, require_super_admin, require_admin
from app.schemas.document import (
    DocumentResponse, DocumentStatusResponse, UploadMetadata,
    ScopeInfo, CategoryInfo, VALID_SCOPES, VALID_CATEGORIES,
)
from app.models.document import Document, DocumentStatus, DocumentScope, DocumentCategory
from app.services.indexing import process_document_async
from pydantic import BaseModel

router = APIRouter()

# Resolve to absolute path so it works regardless of the working directory at startup
_DEFAULT_UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "uploads")
UPLOAD_DIR = os.path.abspath(os.getenv("UPLOAD_DIR", _DEFAULT_UPLOAD_DIR))

# Docs dir (internal knowledge files — not CVs)
_DEFAULT_DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "docs")
DOCS_DIR = os.path.abspath(os.getenv("DOCS_DIR", _DEFAULT_DOCS_DIR))

# Map scope value → folder name on disk
# "public" documents go into "external/" to match the docs/ folder convention
SCOPE_TO_FOLDER: dict[str, str] = {
    "internal":   "internal",
    "public":     "external",
    "admin-only": "internal",  # admin-only stored alongside internal files
}

def _scope_folder(scope: str) -> str:
    return SCOPE_TO_FOLDER.get(scope, scope)

# In-memory token store: token → (file_path, expire_timestamp)
_preview_tokens: dict[str, tuple[str, float]] = {}
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {"pdf", "docx", "doc", "txt", "xlsx"}

# Scopes hợp lệ — mở rộng thêm admin-only mà không cần migration Enum
_VALID_SCOPES_EXTENDED = VALID_SCOPES | {"admin-only"}

# In-memory store cho custom categories
_custom_categories: dict[str, CategoryInfo] = {}


# ─── Pydantic bodies cho các endpoint mới ──────────────────────────────────────

class ScopeUpdateBody(BaseModel):
    scope: str

class CategoryCreateBody(BaseModel):
    key: str
    label: str
    scope: str  # "internal" | "public" | "both"

class CategoryUpdateBody(BaseModel):
    label: str
    scope: str  # "internal" | "public" | "both"

# Nhãn hiển thị cho FE
SCOPE_META = {
    "internal": ScopeInfo(
        value="internal",
        label="Nội bộ",
        description="Chỉ nhân viên đã đăng nhập mới có thể truy vấn",
        color="emerald",
    ),
    "public": ScopeInfo(
        value="public",
        label="Công khai",
        description="Phục vụ chatbot website, khách hàng có thể hỏi",
        color="blue",
    ),
}

CATEGORY_META = {
    "hr":         CategoryInfo(value="hr",         label="Nhân sự & HR",          scope="internal"),
    "legal":      CategoryInfo(value="legal",       label="Pháp lý & Hợp đồng",    scope="internal"),
    "process":    CategoryInfo(value="process",     label="Quy trình nội bộ",       scope="internal"),
    "finance":    CategoryInfo(value="finance",     label="Báo cáo & Tài chính",    scope="internal"),
    "sop":        CategoryInfo(value="sop",         label="Chính sách & SOP",       scope="internal"),
    "public-faq": CategoryInfo(value="public-faq",  label="FAQ & Hỗ trợ",           scope="public"),
    "other":      CategoryInfo(value="other",       label="Khác",                   scope="both"),
}


# ─── Metadata endpoints (FE dùng để render dropdown/toggle) ────────────────────

@router.get("/meta/scopes", response_model=List[ScopeInfo])
def get_scopes():
    """Trả về danh sách scope với label/description để FE hiển thị toggle."""
    return list(SCOPE_META.values())


@router.get("/meta/categories", response_model=List[CategoryInfo])
def get_categories(scope: Optional[str] = None):
    """
    Trả về danh sách category.
    Nếu truyền ?scope=internal thì chỉ trả về categories phù hợp với internal.
    """
    cats = list(CATEGORY_META.values())
    if scope:
        cats = [c for c in cats if c.scope in (scope, "both")]
    return cats


# ─── TASK 2: GET /categories — danh sách category (built-in + custom) ──────────

@router.get("/categories", response_model=List[CategoryInfo])
def list_all_categories(
    scope: Optional[str] = None,
    _admin: dict = Depends(require_super_admin),
):
    """Trả về danh sách tất cả category (CATEGORY_META + _custom_categories)."""
    merged = {**CATEGORY_META, **_custom_categories}
    cats = list(merged.values())
    if scope:
        cats = [c for c in cats if c.scope in (scope, "both")]
    return cats


# ─── TASK 2: POST /categories — tạo custom category ───────────────────────────

@router.post("/categories", response_model=CategoryInfo, status_code=201)
def create_category(
    body: CategoryCreateBody,
    _admin: dict = Depends(require_super_admin),
):
    """Tạo custom category mới lưu vào bộ nhớ (không cần DB)."""
    # Validate key format: chỉ a-z, 0-9, dấu gạch ngang
    if not re.fullmatch(r"[a-z0-9\-]+", body.key):
        raise HTTPException(
            status_code=400,
            detail="key chỉ được chứa ký tự a-z, 0-9 và dấu gạch ngang (-)"
        )

    # Không được trùng key đã có trong CATEGORY_META
    if body.key in CATEGORY_META:
        raise HTTPException(
            status_code=409,
            detail=f"key '{body.key}' đã tồn tại trong danh sách category mặc định"
        )

    if body.key in _custom_categories:
        raise HTTPException(
            status_code=409,
            detail=f"key '{body.key}' đã tồn tại trong danh sách custom category"
        )

    valid_cat_scopes = {"internal", "public", "both"}
    if body.scope not in valid_cat_scopes:
        raise HTTPException(
            status_code=400,
            detail=f"scope của category phải là một trong: {', '.join(valid_cat_scopes)}"
        )

    new_cat = CategoryInfo(value=body.key, label=body.label, scope=body.scope)
    _custom_categories[body.key] = new_cat
    return new_cat


# ─── PUT /categories/{key} — cập nhật label/scope của category ────────────────

@router.put("/categories/{key}", response_model=CategoryInfo)
def update_category(
    key: str,
    body: CategoryUpdateBody,
    _admin: dict = Depends(require_super_admin),
):
    """Cập nhật label và scope của một category (built-in hoặc custom)."""
    valid_cat_scopes = {"internal", "public", "both"}
    if body.scope not in valid_cat_scopes:
        raise HTTPException(
            status_code=400,
            detail=f"scope phải là một trong: {', '.join(valid_cat_scopes)}"
        )

    if key in CATEGORY_META:
        updated = CategoryInfo(value=key, label=body.label, scope=body.scope)
        CATEGORY_META[key] = updated
        return updated

    if key in _custom_categories:
        updated = CategoryInfo(value=key, label=body.label, scope=body.scope)
        _custom_categories[key] = updated
        return updated

    raise HTTPException(status_code=404, detail=f"Category '{key}' không tồn tại")


# ─── DELETE /categories/{key} — xóa custom category ───────────────────────────

@router.delete("/categories/{key}")
def delete_category(
    key: str,
    _admin: dict = Depends(require_super_admin),
):
    """Xóa một custom category. Không thể xóa category mặc định (built-in)."""
    if key in CATEGORY_META:
        raise HTTPException(
            status_code=400,
            detail=f"Không thể xóa category mặc định '{key}'. Chỉ có thể xóa category tùy chỉnh."
        )

    if key not in _custom_categories:
        raise HTTPException(status_code=404, detail=f"Category '{key}' không tồn tại")

    del _custom_categories[key]
    return {"status": "success", "message": f"Đã xóa danh mục '{key}'"}


# ─── DELETE /all — xóa toàn bộ tài liệu (SuperAdmin) ──────────────────────────

@router.delete("/all")
def delete_all_documents(
    db: Session = Depends(get_database_session),
    admin: dict = Depends(require_super_admin),
):
    """Xóa toàn bộ tài liệu trong DB và file vật lý trên disk."""
    from app.models.document import DocumentChunk

    docs = db.query(Document).all()

    for doc in docs:
        # Xóa chunks trước
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()

        # Xóa file vật lý — tìm trong docs/ trước, rồi fallback uploads/
        for candidate in [
            os.path.join(DOCS_DIR, _scope_folder(doc.scope), doc.filename),
            os.path.join(DOCS_DIR, doc.scope, doc.filename),
            os.path.join(DOCS_DIR, doc.filename),
            os.path.join(UPLOAD_DIR, _scope_folder(doc.scope), doc.filename),
            os.path.join(UPLOAD_DIR, doc.scope, doc.filename),
            os.path.join(UPLOAD_DIR, doc.filename),
        ]:
            if os.path.exists(candidate):
                try:
                    os.remove(candidate)
                except Exception as e:
                    print(f"Error deleting file {candidate}: {e}")
                break

        db.delete(doc)

    db.commit()
    return {"status": "success", "message": f"Đã xóa {len(docs)} tài liệu"}


# ─── Upload ────────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadMetadata)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    scope: str = Form("internal"),
    category: str = Form("other"),
    description: Optional[str] = Form(None),
    db: Session = Depends(get_database_session),
    user: dict = Depends(require_admin),
):
    # ── Validate file ──────────────────────────────────────────────────────────
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ")

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng không được hỗ trợ. Chấp nhận: {', '.join(ALLOWED_EXTENSIONS).upper()}"
        )

    # ── Validate scope & category ──────────────────────────────────────────────
    if scope not in VALID_SCOPES:
        raise HTTPException(status_code=400, detail=f"scope không hợp lệ: {scope}")

    if category not in VALID_CATEGORIES:
        raise HTTPException(status_code=400, detail=f"category không hợp lệ: {category}")

    # Kiểm tra category có phù hợp với scope không
    cat_meta = CATEGORY_META.get(category)
    if cat_meta and cat_meta.scope not in (scope, "both"):
        raise HTTPException(
            status_code=400,
            detail=f"Category '{category}' không phù hợp với scope '{scope}'"
        )

    # ── Đọc và kiểm tra kích thước ────────────────────────────────────────────
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File vượt quá giới hạn 10MB")

    # ── Lưu file vật lý ───────────────────────────────────────────────────────
    # Lưu vào docs/internal/ hoặc docs/external/ (uploads/ chỉ dành cho CV)
    scope_dir = os.path.join(DOCS_DIR, _scope_folder(scope))
    os.makedirs(scope_dir, exist_ok=True)

    # Tránh trùng tên: thêm prefix timestamp nếu cần
    target_path = os.path.join(scope_dir, file.filename)
    if os.path.exists(target_path):
        import time
        stem, suffix = (file.filename.rsplit(".", 1) + [""])[:2]
        file.filename = f"{stem}_{int(time.time())}.{suffix}" if suffix else f"{stem}_{int(time.time())}"
        target_path = os.path.join(scope_dir, file.filename)

    with open(target_path, "wb") as f:
        f.write(content)

    # ── Tạo record DB ─────────────────────────────────────────────────────────
    user_id = str(user.get("user", {}).get("id", "unknown"))
    db_doc = Document(
        filename=file.filename,
        original_name=file.filename,
        type=ext,
        category=category,
        scope=scope,
        description=description,
        uploaded_by=user_id,
        file_size=len(content),
        status=DocumentStatus.PENDING,
    )
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)

    # ── Background indexing ────────────────────────────────────────────────────
    background_tasks.add_task(process_document_async, db_doc.id, target_path)

    scope_label = SCOPE_META[scope].label
    category_label = CATEGORY_META.get(category, CategoryInfo(value=category, label=category, scope="both")).label

    return UploadMetadata(
        document=db_doc,
        scope_label=scope_label,
        category_label=category_label,
        message=f"Đã nạp thành công · {scope_label} · {category_label}",
    )


# ─── List documents ────────────────────────────────────────────────────────────

@router.get("", response_model=List[DocumentResponse])
def get_documents(
    scope: Optional[str] = None,
    category: Optional[str] = None,
    status: Optional[str] = None,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user),
):
    query = db.query(Document)
    if scope:
        query = query.filter(Document.scope == scope)
    if category:
        query = query.filter(Document.category == category)
    if status:
        query = query.filter(Document.status == status)
    return query.order_by(Document.created_at.desc()).all()


# ─── Delete document ───────────────────────────────────────────────────────────

@router.delete("/{doc_id}")
def delete_document(
    doc_id: int,
    db: Session = Depends(get_database_session),
    admin: dict = Depends(get_current_admin),
):
    from app.models.document import DocumentChunk
    db_doc = db.query(Document).filter(Document.id == doc_id).first()
    if not db_doc:
        raise HTTPException(status_code=404, detail="Document not found")

    db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()

    # Xóa file — tìm trong docs/ trước (knowledge files), rồi fallback uploads/ (legacy)
    for candidate in [
        os.path.join(DOCS_DIR, _scope_folder(db_doc.scope), db_doc.filename),
        os.path.join(DOCS_DIR, db_doc.scope, db_doc.filename),
        os.path.join(DOCS_DIR, db_doc.filename),
        os.path.join(UPLOAD_DIR, _scope_folder(db_doc.scope), db_doc.filename),
        os.path.join(UPLOAD_DIR, db_doc.scope, db_doc.filename),
        os.path.join(UPLOAD_DIR, db_doc.filename),
    ]:
        if os.path.exists(candidate):
            try:
                os.remove(candidate)
            except Exception as e:
                print(f"Error deleting file {candidate}: {e}")
            break

    db.delete(db_doc)
    db.commit()
    return {"status": "success", "message": "Đã xóa tài liệu và dữ liệu liên quan"}


# ─── TASK 1: PATCH /{doc_id}/scope — đổi scope của document ──────────────────

@router.patch("/{doc_id}/scope", response_model=DocumentResponse)
def update_document_scope(
    doc_id: int,
    body: ScopeUpdateBody,
    db: Session = Depends(get_database_session),
    _admin: dict = Depends(get_current_admin),
):
    """Đổi scope của document giữa internal / public / admin-only."""
    if body.scope not in _VALID_SCOPES_EXTENDED:
        raise HTTPException(
            status_code=400,
            detail=f"scope không hợp lệ: '{body.scope}'. Các giá trị hợp lệ: {', '.join(sorted(_VALID_SCOPES_EXTENDED))}"
        )

    db_doc = db.query(Document).filter(Document.id == doc_id).first()
    if not db_doc:
        raise HTTPException(status_code=404, detail="Document not found")

    db_doc.scope = body.scope
    db.commit()
    db.refresh(db_doc)
    return db_doc


# ─── Document status ───────────────────────────────────────────────────────────

@router.get("/{doc_id}/status", response_model=DocumentStatusResponse)
def get_document_status(
    doc_id: int,
    db: Session = Depends(get_database_session),
):
    db_doc = db.query(Document).filter(Document.id == doc_id).first()
    if not db_doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return db_doc


# ─── Preview URL (signed token, no Bearer required for iframe) ─────────────────

TOKEN_TTL = 900  # 15 phút


def _purge_expired_tokens() -> None:
    """Xóa các token đã hết hạn khỏi bộ nhớ."""
    now = time.time()
    expired = [t for t, (_, exp) in _preview_tokens.items() if exp <= now]
    for t in expired:
        _preview_tokens.pop(t, None)


@router.get("/{doc_id}/preview-url")
def get_preview_url(
    doc_id: int,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user),
):
    """Trả về temporary URL để FE dùng trong iframe mà không cần Auth header."""
    db_doc = db.query(Document).filter(Document.id == doc_id).first()
    if not db_doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Xác định đường dẫn file vật lý — thử docs/ trước (internal knowledge), rồi uploads/
    candidates = [
        os.path.join(DOCS_DIR, _scope_folder(db_doc.scope), db_doc.filename),
        os.path.join(DOCS_DIR, db_doc.scope, db_doc.filename),
        os.path.join(DOCS_DIR, db_doc.filename),
        os.path.join(UPLOAD_DIR, _scope_folder(db_doc.scope), db_doc.filename),
        os.path.join(UPLOAD_DIR, db_doc.scope, db_doc.filename),
        os.path.join(UPLOAD_DIR, db_doc.filename),
    ]
    file_path = next((os.path.abspath(p) for p in candidates if os.path.exists(p)), None)
    if not file_path:
        raise HTTPException(status_code=404, detail="File vật lý không tìm thấy")

    # Dọn token cũ rồi tạo token mới
    _purge_expired_tokens()
    token = secrets.token_urlsafe(32)
    _preview_tokens[token] = (file_path, time.time() + TOKEN_TTL)

    preview_url = f"/v1/knowledge/documents/{doc_id}/file?token={token}"
    return {"preview_url": preview_url, "expires_in": TOKEN_TTL}


# ─── Serve file vật lý qua token (cho iframe) ─────────────────────────────────

CONTENT_TYPES: dict[str, str] = {
    "pdf":  "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "doc":  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "xls":  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "txt":  "text/plain; charset=utf-8",
}


@router.get("/{doc_id}/file")
def serve_document_file(
    doc_id: int,
    token: str = Query(...),
    db: Session = Depends(get_database_session),
):
    """Serve file vật lý. Xác thực qua query param token (không cần Bearer header)."""
    entry = _preview_tokens.get(token)
    if entry is None:
        raise HTTPException(status_code=401, detail="Token không hợp lệ hoặc đã hết hạn")

    file_path, expire_ts = entry
    if time.time() > expire_ts:
        _preview_tokens.pop(token, None)
        raise HTTPException(status_code=401, detail="Token đã hết hạn")

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File không tồn tại trên server")

    ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
    media_type = CONTENT_TYPES.get(ext, "application/octet-stream")

    return FileResponse(
        path=file_path,
        media_type=media_type,
        headers={"Content-Disposition": "inline"},
    )
