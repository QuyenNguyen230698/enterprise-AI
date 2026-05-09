from fastapi import Depends
from sqlalchemy.orm import Session
from app.database import get_db
from app.core.security import get_current_user, require_admin, require_permission, get_current_user_optional

def get_database_session(db: Session = Depends(get_db)):
    return db

def get_current_admin(admin: dict = Depends(require_admin)):
    return admin

def get_current_chat_user(user: dict = Depends(require_permission("KNOWLEDGE"))):
    return user

