from fastapi import Depends
from sqlalchemy.orm import Session
from app.database import get_db
from app.core.security import get_current_user, require_admin, require_permission, get_current_user_optional, require_super_admin

def get_database_session(db: Session = Depends(get_db)):
    return db

def get_current_admin(admin: dict = Depends(require_admin)):
    return admin

def get_current_super_admin(admin: dict = Depends(require_super_admin)):
    return admin

def get_current_chat_user(user: dict = Depends(get_current_user)):
    """
    Cho phép truy cập nếu có quyền KNOWLEDGE, Chat AI hoặc Documents.
    Dùng cho các tính năng cơ bản (xem thread, chat, xem tài liệu).
    """
    if user.get("isSuperAdmin"):
        return user
        
    perms = user.get("permissions", {})
    # Kiểm tra bất kỳ quyền nào liên quan đến Knowledge/AI
    allowed_keys = {"KNOWLEDGE", "CHAT AI", "DOCUMENTS"}
    has_perm = any(k.upper() in allowed_keys for k in perms.keys() if "view" in perms.get(k, []))
    
    if has_perm:
        return user
        
    raise HTTPException(
        status_code=403,
        detail="Bạn không có quyền truy cập Chat AI / Tài liệu."
    )

