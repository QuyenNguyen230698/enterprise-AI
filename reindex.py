import os
import asyncio
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.indexing import process_document_async

async def reindex_all():
    db = SessionLocal()
    try:
        # Xóa các chunk lỗi
        db.query(DocumentChunk).delete()
        db.commit()
        
        # Lấy tất cả document
        docs = db.query(Document).all()
        print(f"Re-indexing {len(docs)} documents...")
        
        UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
        
        for doc in docs:
            file_path = os.path.join(UPLOAD_DIR, doc.filename)
            if os.path.exists(file_path):
                print(f"Processing {doc.filename}...")
                await process_document_async(doc.id, file_path)
            else:
                print(f"File not found: {file_path}")
                doc.status = DocumentStatus.FAILED
                db.commit()
                
        print("Re-indexing completed!")
    finally:
        db.close()

if __name__ == "__main__":
    asyncio.run(reindex_all())
