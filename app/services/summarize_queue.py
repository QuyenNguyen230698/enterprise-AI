"""
Redis-backed async queue for summarize jobs.

Flow:
  POST /summarize  →  enqueue_summarize_job()  →  returns job_id immediately
  Worker loop      →  _run_worker()            →  calls Gemini, retries on 429
  GET /summarize/job/{job_id}  →  get_job_result()  →  FE polls until done/failed
"""
import asyncio
import json
import os
import uuid
import logging
from datetime import datetime, timezone

import redis.asyncio as aioredis

logger = logging.getLogger("summarize_queue")

# Redis keys
_QUEUE_KEY = "summarize:queue"          # List — LPUSH / BRPOP
_JOB_PREFIX = "summarize:job:"          # Hash per job
_JOB_TTL = 3600                         # 1 hour

# Retry config for Gemini 429
_MAX_RETRIES = 5
_RETRY_DELAYS = [4, 8, 16, 32, 60]     # seconds between retries (exponential)

# Limit concurrent Gemini calls (free tier: 15 RPM ≈ 1 per 4s)
_SEMAPHORE: asyncio.Semaphore | None = None
_redis_client: aioredis.Redis | None = None


def _get_redis() -> aioredis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.from_url(
            os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            decode_responses=True,
        )
    return _redis_client


async def enqueue_summarize_job(thread_id: str, user_id: str) -> str:
    """Push a summarize job to Redis queue. Returns job_id."""
    job_id = str(uuid.uuid4())
    r = _get_redis()
    job_data = {
        "job_id": job_id,
        "thread_id": thread_id,
        "user_id": user_id,
        "status": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "retries": 0,
    }
    pipe = r.pipeline()
    pipe.hset(f"{_JOB_PREFIX}{job_id}", mapping=job_data)
    pipe.expire(f"{_JOB_PREFIX}{job_id}", _JOB_TTL)
    pipe.lpush(_QUEUE_KEY, job_id)
    await pipe.execute()
    return job_id


async def get_job_result(job_id: str) -> dict | None:
    """Return job status/result dict, or None if job not found."""
    r = _get_redis()
    data = await r.hgetall(f"{_JOB_PREFIX}{job_id}")
    return data if data else None


def _build_providers() -> list:
    """Return list of (name, provider) to try in order: Gemini → HuggingFace → PEB."""
    from app.ai_providers.gemini import GeminiProvider
    from app.ai_providers.huggingface import HuggingFaceProvider
    from app.ai_providers.peb import PebProvider

    providers = []
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key:
        providers.append(("Gemini", GeminiProvider({"api_key": gemini_key, "model": "gemini-2.0-flash"})))

    hf_key = os.getenv("HUGGINGFACE_API_KEY", "")
    if hf_key:
        providers.append(("HuggingFace", HuggingFaceProvider({
            "api_key": hf_key,
            "model": "deepseek-ai/DeepSeek-V3.2-Exp:novita",
        })))

    peb_key = os.getenv("PEB_API_KEY", "")
    peb_model = os.getenv("PEB_MODEL", "qwen3.6:35b")
    if peb_key:
        providers.append(("PEB", PebProvider({"api_key": peb_key, "model": peb_model})))

    return providers


async def _call_provider(name: str, provider, prompt: str) -> str:
    """Call generate_chat_stream, handle sync/async difference for HuggingFace."""
    import inspect
    full_text = ""
    stream = provider.generate_chat_stream(prompt, "", [])
    if inspect.isasyncgen(stream):
        async for chunk in stream:
            full_text += chunk
    else:
        # HuggingFace uses sync OpenAI client — run in thread to avoid blocking
        import asyncio
        def _sync_collect():
            text = ""
            for chunk in provider.generate_chat_stream(prompt, "", []):
                text += chunk
            return text
        full_text = await asyncio.get_event_loop().run_in_executor(None, _sync_collect)
    return full_text


async def _process_job(job_id: str) -> None:
    """Fetch job from Redis, run summarize with provider fallback + retry, write result back."""
    from app.database import SessionLocal
    from app.models.document import ChatMessage, ChatThread
    from app.ai_providers.base import ProviderError

    r = _get_redis()
    job = await r.hgetall(f"{_JOB_PREFIX}{job_id}")
    if not job:
        return

    thread_id = job["thread_id"]
    await r.hset(f"{_JOB_PREFIX}{job_id}", "status", "processing")

    db = SessionLocal()
    try:
        thread = db.query(ChatThread).filter(ChatThread.id == thread_id).first()
        if not thread:
            await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={"status": "failed", "error": "Thread not found"})
            return

        messages = (
            db.query(ChatMessage)
            .filter(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )
        if not messages:
            await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={"status": "done", "summary": "Hội thoại chưa có tin nhắn nào."})
            return

        conversation_text = "\n".join([
            f"{'Người dùng' if m.role == 'user' else 'AI'}: {m.content}"
            for m in messages
        ])[:6000]

        prompt = (
            "Tóm tắt cuộc hội thoại sau thành 3-5 bullet points ngắn gọn bằng tiếng Việt, "
            "tập trung vào những điểm chính và kết luận:\n\n"
            f"{conversation_text}\n\n"
            "Định dạng output:\n• [điểm 1]\n• [điểm 2]\n..."
        )
    finally:
        db.close()

    providers = _build_providers()
    if not providers:
        await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={"status": "failed", "error": "No AI provider configured"})
        return

    global _SEMAPHORE
    attempt = 0
    provider_idx = 0  # start with Gemini

    while attempt < _MAX_RETRIES and provider_idx < len(providers):
        p_name, provider = providers[provider_idx]
        try:
            async with _SEMAPHORE:
                full_text = await _call_provider(p_name, provider, prompt)

            await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={
                "status": "done",
                "summary": full_text.strip(),
                "provider": p_name,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            })
            logger.info(f"[summarize] job {job_id} done via {p_name} (attempt {attempt + 1})")
            return

        except ProviderError as e:
            is_rate_limit = "Rate limit" in str(e) or getattr(e, "code", "") == "RATE_LIMITED"
            if is_rate_limit:
                next_provider_idx = provider_idx + 1
                if next_provider_idx < len(providers):
                    # Có fallback provider — chuyển ngay, không cần chờ
                    next_name = providers[next_provider_idx][0]
                    logger.warning(f"[summarize] job {job_id} {p_name} rate-limited, switching to {next_name}")
                    await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={
                        "status": "retrying",
                        "retries": attempt + 1,
                        "provider": f"{p_name} → {next_name}",
                    })
                    provider_idx = next_provider_idx
                    attempt += 1
                else:
                    # Hết fallback — chờ rồi retry lại từ đầu
                    delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
                    logger.warning(f"[summarize] job {job_id} all providers rate-limited, retry in {delay}s")
                    await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={
                        "status": "retrying",
                        "retries": attempt + 1,
                        "next_retry_in": delay,
                    })
                    await asyncio.sleep(delay)
                    provider_idx = 0  # reset về Gemini
                    attempt += 1
            else:
                await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={"status": "failed", "error": f"[{p_name}] {e}"})
                logger.error(f"[summarize] job {job_id} failed: {e}")
                return
        except Exception as e:
            await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={"status": "failed", "error": f"[{p_name}] {str(e)}"})
            logger.error(f"[summarize] job {job_id} unexpected error via {p_name}: {e}")
            return

    await r.hset(f"{_JOB_PREFIX}{job_id}", mapping={
        "status": "failed",
        "error": "Max retries exceeded (all providers rate limited)",
    })


async def start_summarize_worker() -> None:
    """Long-running coroutine — BRPOP jobs from Redis and process them."""
    global _SEMAPHORE
    _SEMAPHORE = asyncio.Semaphore(1)  # 1 concurrent Gemini call at a time

    r = _get_redis()
    logger.info("[summarize_worker] started")
    while True:
        try:
            # Block up to 5s waiting for a job
            item = await r.brpop(_QUEUE_KEY, timeout=5)
            if item is None:
                continue
            _, job_id = item
            asyncio.create_task(_process_job(job_id))
        except Exception as e:
            logger.error(f"[summarize_worker] loop error: {e}")
            await asyncio.sleep(2)
