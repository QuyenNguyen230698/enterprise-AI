import os
import time
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models.document import Document, DocumentStatus
from app.services.indexing import process_document_async

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Watcher")

class DocHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        self.process(event.src_path)

    def on_moved(self, event):
        if event.is_directory:
            return
        self.process(event.dest_path)

    def process(self, file_path):
        filename = os.path.basename(file_path)
        if filename.startswith(".") or not any(filename.lower().endswith(ext) for ext in [".pdf", ".docx", ".txt"]):
            return

        logger.info(f"New file detected: {filename}")
        
        # Wait a bit for file to be fully written
        time.sleep(1)

        db = SessionLocal()
        try:
            # Check if already exists
            existing = db.query(Document).filter(Document.filename == filename).first()
            if not existing:
                logger.info(f"Indexing new file: {filename}")
                db_doc = Document(
                    filename=filename,
                    type=filename.split(".")[-1].lower(),
                    category="auto-scanned",
                    scope="internal", # Default for auto-scanned
                    status=DocumentStatus.PENDING,
                    uploaded_by="system-watcher"
                )
                db.add(db_doc)
                db.commit()
                db.refresh(db_doc)
                
                # Run indexing
                # In a real watcher service, we call the indexing function directly
                from app.services.indexing import process_document_sync_wrapper
                process_document_sync_wrapper(db_doc.id, file_path)
                logger.info(f"Successfully indexed: {filename}")
            else:
                logger.info(f"File {filename} already indexed. Skipping.")
        except Exception as e:
            logger.error(f"Error processing {filename}: {str(e)}")
        finally:
            db.close()

def start_watcher(path):
    event_handler = DocHandler()
    observer = Observer()
    observer.schedule(event_handler, path, recursive=False)
    observer.start()
    logger.info(f"File watcher started on: {path}")
    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
    start_watcher(UPLOAD_DIR)
