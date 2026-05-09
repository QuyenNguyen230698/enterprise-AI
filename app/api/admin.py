from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.dependencies import get_database_session, get_current_admin

router = APIRouter()

@router.get("/dashboard")
async def admin_dashboard(
    db: Session = Depends(get_database_session),
    admin: dict = Depends(get_current_admin)
):
    # Stats, doc status, active providers, etc.
    return {"message": "Admin dashboard metrics"}
