from sqlalchemy.orm import Session
from sqlalchemy import select
from app.schemas.chat import ChatRequest
from app.ai_providers.base import ProviderError
from app.ai_providers.huggingface import HuggingFaceProvider
from app.ai_providers.gemini import GeminiProvider
from app.ai_providers.peb import PebProvider
from app.models.document import DocumentChunk, ChatThread, ChatMessage
import json
import asyncio
import os
import uuid
from datetime import datetime, timezone
from dotenv import load_dotenv
import redis

load_dotenv()

redis_client = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))

# Tên hiển thị → key lookup
_PROVIDER_ALIASES = {
    "gemini": "gemini",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "peb": "peb",
}


def _all_providers() -> dict:
    """Build map key → (display_name, provider_instance) cho tất cả provider đã cấu hình."""
    providers = {}
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key:
        providers["gemini"] = ("Gemini", GeminiProvider({"api_key": gemini_key, "model": "gemini-2.0-flash"}))

    hf_key = os.getenv("HUGGINGFACE_API_KEY", "")
    if hf_key:
        providers["huggingface"] = ("HuggingFace", HuggingFaceProvider({
            "api_key": hf_key,
            "model": "deepseek-ai/DeepSeek-V3.2-Exp:novita",
        }))

    peb_key = os.getenv("PEB_API_KEY", "")
    peb_model = os.getenv("PEB_MODEL", "qwen3.6:35b")
    if peb_key:
        providers["peb"] = ("PEB", PebProvider({"api_key": peb_key, "model": peb_model}))

    return providers


def _build_provider_chain(requested: str | None, all_providers: dict) -> list:
    """
    Trả về danh sách (name, provider) theo thứ tự ưu tiên:
    - Nếu requested != None → provider đó đứng đầu, các provider còn lại làm fallback
    - Nếu None → thứ tự mặc định: Gemini → HuggingFace → PEB
    """
    default_order = ["gemini", "huggingface", "peb"]
    key = _PROVIDER_ALIASES.get((requested or "").lower())

    if key and key in all_providers:
        # Đưa provider được chọn lên đầu, fallback là các provider còn lại theo thứ tự mặc định
        chain = [all_providers[key]]
        for k in default_order:
            if k != key and k in all_providers:
                chain.append(all_providers[k])
        return chain
    else:
        return [all_providers[k] for k in default_order if k in all_providers]


async def _stream_provider(name: str, provider, message: str, context: str, history: list):
    """Yield chunks — xử lý cả async generator (Gemini/PEB) lẫn sync generator (HuggingFace)."""
    import inspect
    stream = provider.generate_chat_stream(message, context, history)
    if inspect.isasyncgen(stream):
        async for chunk in stream:
            yield chunk
    else:
        def _collect():
            return "".join(chunk for chunk in provider.generate_chat_stream(message, context, history))
        text = await asyncio.get_event_loop().run_in_executor(None, _collect)
        yield text


async def handle_chat_request(request: ChatRequest, db: Session, user_info: dict = None):
    all_providers = _all_providers()
    provider_chain = _build_provider_chain(request.provider, all_providers)

    # Embedding luôn dùng Gemini (vector dimension 768 khớp DB)
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    gemini_embedder = GeminiProvider({"api_key": gemini_key, "model": "gemini-2.0-flash"})

    # 1. Thread / session
    thread_id = request.thread_id or str(uuid.uuid4())
    user_id = user_info.get("user", {}).get("id") if user_info else "guest"

    # 2. Lịch sử chat (sliding window)
    history = []
    if request.scope == "internal":
        past = db.query(ChatMessage).filter(ChatMessage.thread_id == thread_id).order_by(ChatMessage.created_at.desc()).limit(10).all()
        for msg in reversed(past):
            history.append({"role": msg.role, "content": msg.content})
    elif request.scope == "public":
        past_data = redis_client.get(f"chat_history:{thread_id}")
        if past_data:
            history = json.loads(past_data)[-10:]

    # 3. Embed & vector search
    query_embedding = await gemini_embedder.embed_text(request.message)
    if request.scope == "public":
        stmt = select(DocumentChunk).where(DocumentChunk.scope == "public").order_by(DocumentChunk.embedding.cosine_distance(query_embedding)).limit(3)
    else:
        stmt = select(DocumentChunk).order_by(DocumentChunk.embedding.cosine_distance(query_embedding)).limit(3)
    results = db.scalars(stmt).all()

    print(f"DEBUG: Scope={request.scope}, Provider={request.provider or 'auto'}, ThreadID={thread_id}", flush=True)
    print(f"DEBUG: Found {len(results)} chunks", flush=True)
    for i, r in enumerate(results):
        dist = db.scalar(select(DocumentChunk.embedding.cosine_distance(query_embedding)).where(DocumentChunk.id == r.id))
        print(f"DEBUG: Chunk {i} ID={r.id} Dist={dist:.4f} Content={r.content[:50]}...", flush=True)

    context = "\n\n".join([r.content for r in results]) if results else "No relevant documentation found."

    source_filenames = []
    if results:
        from app.models.document import Document as DocModel
        docs = db.query(DocModel).filter(DocModel.id.in_({r.document_id for r in results})).all()
        source_filenames = [d.filename for d in docs]

    full_ai_response = ""
    used_provider = None

    # 4. Stream với provider chain (fallback tự động khi rate limit)
    for p_name, provider in provider_chain:
        try:
            async for chunk in _stream_provider(p_name, provider, request.message, context, history):
                full_ai_response += chunk
                yield f"data: {json.dumps({'content': chunk, 'thread_id': thread_id, 'provider': p_name})}\n\n"
            used_provider = p_name
            print(f"[chat] responded via {p_name}", flush=True)
            break
        except ProviderError as e:
            is_rate_limit = "Rate limit" in str(e) or getattr(e, "code", "") == "RATE_LIMITED"
            if is_rate_limit:
                print(f"[chat] {p_name} rate-limited, trying next provider...", flush=True)
                continue
            print(f"[ERROR] {p_name} chat failed: {e}", flush=True)
            break
        except Exception as e:
            print(f"[ERROR] {p_name} chat unexpected error: {e}", flush=True)
            break

    if not used_provider:
        yield f"data: {json.dumps({'error': 'AI tạm thời không khả dụng. Vui lòng thử lại sau.', 'thread_id': thread_id})}\n\n"
        yield f"data: {json.dumps({'content': '[DONE]'})}\n\n"
        return

    # 4b. Gửi sources xuống stream trước khi kết thúc
    if source_filenames:
        yield f"data: {json.dumps({'sources': source_filenames})}\n\n"

    # 5. Lưu lịch sử
    if request.scope == "internal":
        thread = db.query(ChatThread).filter(ChatThread.id == thread_id).first()
        if not thread:
            thread = ChatThread(id=thread_id, user_id=str(user_id), scope="internal", title=request.message[:50])
            db.add(thread)
        else:
            thread.updated_at = datetime.now(timezone.utc)
        sources_json = json.dumps(source_filenames, ensure_ascii=False)
        db.add_all([
            ChatMessage(thread_id=thread_id, role="user", content=request.message, sources="[]"),
            ChatMessage(thread_id=thread_id, role="model", content=full_ai_response, sources=sources_json),
        ])
        db.commit()
    else:
        history.append({"role": "user", "content": request.message})
        history.append({"role": "model", "content": full_ai_response})
        redis_client.setex(f"chat_history:{thread_id}", 1800, json.dumps(history))

    yield f"data: {json.dumps({'content': '[DONE]'})}\n\n"
