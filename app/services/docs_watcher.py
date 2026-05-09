"""
Watches docs/internal and docs/external folders.
Any new file dropped there is automatically indexed into the knowledge base.
"""
import os
import asyncio
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from app.database import SessionLocal
from app.models.document import Document, DocumentStatus
from app.services.indexing import process_document_async

# Use absolute path resolved from this file's location to avoid cwd-dependent bugs
_BASE_DIR = Path(__file__).resolve().parent.parent.parent
DOCS_ROOT = Path(os.getenv("DOCS_DIR", str(_BASE_DIR / "docs")))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(_BASE_DIR / "uploads")))
SUPPORTED = {".pdf", ".docx", ".doc", ".txt", ".xlsx"}

SCOPE_MAP = {
    "internal": "internal",
    "external": "public",
}


def _get_scope(folder_name: str) -> str:
    return SCOPE_MAP.get(folder_name, "internal")


async def _index_file(file_path: Path, scope: str):
    db = SessionLocal()
    try:
        # Avoid re-indexing if already tracked
        existing = db.query(Document).filter(Document.filename == file_path.name, Document.scope == scope).first()
        if existing:
            print(f"[watcher] Already indexed: {file_path.name}")
            return

        # File stays in docs/ — no copy to uploads/ (uploads/ is for CVs only)
        doc = Document(
            filename=file_path.name,
            type=file_path.suffix.lstrip(".").lower(),
            category=scope,
            scope=scope,
            uploaded_by="docs_watcher",
            status=DocumentStatus.PENDING,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        print(f"[watcher] Indexing {file_path.name} (scope={scope}) id={doc.id}")
        # Pass the original docs/ path — no copy needed
        await process_document_async(doc.id, str(file_path))
    except Exception as e:
        print(f"[watcher] Error indexing {file_path}: {e}")
    finally:
        db.close()


class DocsHandler(FileSystemEventHandler):
    def __init__(self, scope: str):
        self.scope = scope

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() not in SUPPORTED:
            return
        print(f"[watcher] New file detected: {path}")
        # asyncio.run() fails if an event loop is already running (FastAPI context).
        # Use a new thread-safe approach instead.
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(_index_file(path, self.scope), loop)
            else:
                loop.run_until_complete(_index_file(path, self.scope))
        except RuntimeError:
            asyncio.run(_index_file(path, self.scope))


def start_docs_watcher():
    observer = Observer()
    for folder_name, scope in SCOPE_MAP.items():
        watch_dir = DOCS_ROOT / folder_name
        watch_dir.mkdir(parents=True, exist_ok=True)
        handler = DocsHandler(scope=scope)
        observer.schedule(handler, str(watch_dir), recursive=False)
        print(f"[watcher] Watching {watch_dir} → scope={scope}")
    observer.start()
    return observer


async def scan_and_index_existing():
    """Index files already in docs/ folders on startup."""
    for folder_name, scope in SCOPE_MAP.items():
        folder = DOCS_ROOT / folder_name
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in SUPPORTED:
                await _index_file(f, scope)
