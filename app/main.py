import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from sqlalchemy import text
from app.database import engine, Base
import app.models  # noqa: F401 — registers all models with Base

# Create pgvector extension and tables
with engine.connect() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
    conn.commit()

Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: docs watcher
    try:
        from app.services.docs_watcher import start_docs_watcher, scan_and_index_existing
        asyncio.create_task(scan_and_index_existing())
        observer = start_docs_watcher()
    except Exception as e:
        print(f"[startup] Docs watcher failed to start: {e}")
        observer = None

    # Startup: summarize background worker
    from app.services.summarize_queue import start_summarize_worker
    worker_task = asyncio.create_task(start_summarize_worker())

    yield

    # Shutdown
    worker_task.cancel()
    if observer:
        observer.stop()
        observer.join()


app = FastAPI(title="Enterprise Knowledge API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "enterprise-knowledge"}


from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.admin import router as admin_router
from app.api.cv import router as cv_router

app.include_router(documents_router, prefix="/documents", tags=["Documents"])
app.include_router(chat_router, prefix="/chat", tags=["Chat"])
app.include_router(admin_router, prefix="/admin", tags=["Admin"])
app.include_router(cv_router, prefix="/cv", tags=["CV"])
