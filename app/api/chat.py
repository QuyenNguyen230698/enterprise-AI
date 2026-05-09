from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse
from sqlalchemy.orm import Session
from typing import Optional
import json
import os
import uuid
import secrets
from datetime import datetime, timedelta, timezone

from app.api.dependencies import get_database_session, get_current_user_optional, get_current_chat_user
from app.schemas.chat import ChatRequest
from app.services.rag import handle_chat_request

router = APIRouter()


# ─── Streaming chat ────────────────────────────────────────────────────────────

@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    db: Session = Depends(get_database_session),
    user: Optional[dict] = Depends(get_current_user_optional)
):
    if request.scope == "internal" and not user:
        raise HTTPException(status_code=401, detail="Internal chat requires authentication")

    return StreamingResponse(
        handle_chat_request(request, db, user),
        media_type="text/event-stream"
    )


# ─── Thread list ───────────────────────────────────────────────────────────────

@router.get("/history/threads")
async def get_threads(
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import ChatThread, ChatMessage
    from sqlalchemy import func as sql_func
    user_id = str(user.get("user", {}).get("id"))
    threads = (
        db.query(
            ChatThread,
            sql_func.count(ChatMessage.id).label("msg_count")
        )
        .outerjoin(ChatMessage, ChatMessage.thread_id == ChatThread.id)
        .filter(ChatThread.user_id == user_id, ChatThread.is_deleted == False)
        .group_by(ChatThread.id)
        .order_by(ChatThread.updated_at.desc())
        .all()
    )
    result = []
    for thread, msg_count in threads:
        result.append({
            "id": thread.id,
            "title": thread.title,
            "scope": thread.scope,
            "created_at": thread.created_at,
            "updated_at": thread.updated_at,
            "msg_count": msg_count,
        })
    return result


# ─── Thread detail (messages) ──────────────────────────────────────────────────

@router.get("/history/{thread_id}")
async def get_history(
    thread_id: str,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import ChatMessage, ChatThread
    user_id = str(user.get("user", {}).get("id"))
    thread = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    messages = db.query(ChatMessage).filter(ChatMessage.thread_id == thread_id).order_by(ChatMessage.created_at.asc()).all()
    return [
        {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "sources": json.loads(m.sources or "[]"),
            "created_at": m.created_at,
        }
        for m in messages
    ]


# ─── Rename thread ─────────────────────────────────────────────────────────────

@router.patch("/history/{thread_id}")
async def rename_thread(
    thread_id: str,
    body: dict,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import ChatThread
    user_id = str(user.get("user", {}).get("id"))
    thread = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    title = (body.get("title") or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title cannot be empty")
    thread.title = title[:100]
    thread.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"status": "ok", "title": thread.title}


# ─── Delete thread ─────────────────────────────────────────────────────────────

@router.delete("/history/{thread_id}")
async def delete_thread(
    thread_id: str,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import ChatThread
    user_id = str(user.get("user", {}).get("id"))
    thread = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    thread.is_deleted = True
    thread.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"status": "success", "message": "Thread deleted"}


# ─── Export thread ─────────────────────────────────────────────────────────────

@router.get("/history/{thread_id}/export")
async def export_thread(
    thread_id: str,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import ChatMessage, ChatThread
    user_id = str(user.get("user", {}).get("id"))
    thread = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")

    messages = db.query(ChatMessage).filter(ChatMessage.thread_id == thread_id).order_by(ChatMessage.created_at.asc()).all()

    lines = [f"# {thread.title or 'Cuộc hội thoại'}", f"Xuất lúc: {datetime.now().strftime('%d/%m/%Y %H:%M')}", ""]
    for m in messages:
        prefix = "Bạn" if m.role == "user" else "AI"
        lines.append(f"**{prefix}:** {m.content}")
        lines.append("")

    txt_content = "\n".join(lines)
    export_dir = "/tmp/knowledge_exports"
    os.makedirs(export_dir, exist_ok=True)
    file_path = os.path.join(export_dir, f"{thread_id}.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(txt_content)

    safe_title = (thread.title or "chat").replace("/", "-").replace(" ", "_")[:40]
    return FileResponse(file_path, media_type="text/plain", filename=f"{safe_title}.txt")


# ─── Summarize thread (async job queue) ────────────────────────────────────────

@router.post("/history/{thread_id}/summarize")
async def summarize_thread(
    thread_id: str,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    """
    Enqueue a summarize job. Returns job_id immediately.
    FE polls GET /chat/summarize/job/{job_id} for status + result.
    """
    from app.models.document import ChatThread
    from app.services.summarize_queue import enqueue_summarize_job

    user_id = str(user.get("user", {}).get("id"))
    thread = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")

    job_id = await enqueue_summarize_job(thread_id, user_id)
    return {"job_id": job_id, "status": "queued"}


@router.get("/summarize/job/{job_id}")
async def get_summarize_job(
    job_id: str,
    user: dict = Depends(get_current_chat_user)
):
    """
    Poll summarize job status.
    Returns: status (queued | processing | retrying | done | failed), summary (when done), error (when failed).
    """
    from app.services.summarize_queue import get_job_result

    job = await get_job_result(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    return job


# ─── Share thread ──────────────────────────────────────────────────────────────

@router.post("/history/{thread_id}/share")
async def share_thread(
    thread_id: str,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import ChatThread, ThreadShare
    user_id = str(user.get("user", {}).get("id"))
    thread = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")

    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=7)
    share = ThreadShare(thread_id=thread_id, share_token=token, created_by=user_id, expires_at=expires)
    db.add(share)
    db.commit()

    frontend_base = os.getenv("FRONTEND_BASE_URL", "http://localhost:3000")
    share_url = f"{frontend_base}/internal/shared/{token}"
    return {"share_url": share_url, "expires_at": expires}


# ─── TASK 3: POST /attach — upload file tạm đính kèm vào message chat ────────

TEMP_UPLOAD_DIR = os.path.join(os.getenv("UPLOAD_DIR", "./uploads"), "temp")
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

ATTACH_MAX_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/attach")
async def attach_file(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_chat_user),
):
    """
    Upload file tạm để đính kèm vào message chat.
    File được lưu vào ./uploads/temp/ với tên unique.
    Không index vào knowledge base — chỉ dùng 1 lần cho phiên chat.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ")

    content = await file.read()
    if len(content) > ATTACH_MAX_SIZE:
        raise HTTPException(status_code=413, detail="File vượt quá giới hạn 20MB")

    attach_id = str(uuid.uuid4())
    safe_filename = os.path.basename(file.filename)
    stored_name = f"{attach_id}_{safe_filename}"
    dest_path = os.path.join(TEMP_UPLOAD_DIR, stored_name)

    with open(dest_path, "wb") as f:
        f.write(content)

    content_type = file.content_type or "application/octet-stream"

    return {
        "attach_id": attach_id,
        "filename": safe_filename,
        "size": len(content),
        "type": content_type,
    }


# ─── Message feedback ──────────────────────────────────────────────────────────

@router.post("/feedback")
async def submit_feedback(
    body: dict,
    db: Session = Depends(get_database_session),
    user: dict = Depends(get_current_chat_user)
):
    from app.models.document import MessageFeedback, ChatMessage
    user_id = str(user.get("user", {}).get("id"))
    message_id = body.get("message_id")
    rating = body.get("rating")  # 1 or -1

    if rating not in (1, -1):
        raise HTTPException(status_code=400, detail="Rating must be 1 or -1")

    msg = db.query(ChatMessage).filter(ChatMessage.id == message_id).first()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")

    existing = db.query(MessageFeedback).filter(
        MessageFeedback.message_id == message_id,
        MessageFeedback.user_id == user_id
    ).first()
    if existing:
        existing.rating = rating
        existing.note = body.get("note")
    else:
        fb = MessageFeedback(
            message_id=message_id,
            user_id=user_id,
            rating=rating,
            note=body.get("note")
        )
        db.add(fb)
    db.commit()
    return {"status": "ok"}
