import os
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models.document import Document, DocumentStatus, DocumentChunk
from app.ai_providers.gemini import GeminiProvider
import asyncio

def extract_text(file_path: str, ext: str) -> str:
    ext = ext.lower()
    text = ""
    try:
        if ext == "pdf":
            doc = fitz.open(file_path)
            for page in doc:
                text += page.get_text() + "\n"
        elif ext in ["docx", "doc"]:
            doc = DocxDocument(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        elif ext in ["xlsx", "xls"]:
            import openpyxl
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    row_text = "\t".join(str(c) if c is not None else "" for c in row)
                    if row_text.strip():
                        text += row_text + "\n"
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
    except Exception as e:
        print(f"Extraction error for {file_path}: {e}")
    return text.strip()

def split_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
        
    return chunks

async def embed_text_async(text: str) -> list[float]:
    key = os.getenv("GEMINI_API_KEY", "")
    provider = GeminiProvider({"api_key": key})
    return await provider.embed_text(text)

async def process_document_async(document_id: int, file_path: str):
    db: Session = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return
        
        doc.status = DocumentStatus.PROCESSING
        db.commit()

        # 1. Extract text
        ext = file_path.split(".")[-1].lower()
        text = extract_text(file_path, ext)
        if not text:
            raise Exception("No text extracted from document")

        # 2. Split into chunks
        chunks = split_text(text)
        
        # 3. Create chunks with embeddings
        for i, chunk_text in enumerate(chunks):
            embedding = await embed_text_async(chunk_text)
            db_chunk = DocumentChunk(
                document_id=doc.id,
                content=chunk_text,
                scope=doc.scope, # Inherit scope from document
                embedding=embedding,
                chunk_index=i
            )
            db.add(db_chunk)
        
        doc.status = DocumentStatus.COMPLETED
        db.commit()

    except Exception as e:
        print(f"Error processing doc: {e}")
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            doc.status = DocumentStatus.FAILED
            doc.error_message = str(e)[:500]
            db.commit()
    finally:
        db.close()

def process_document_sync_wrapper(document_id: int, file_path: str):
    """
    Synchronous wrapper to run the async process_document_async from non-async contexts.
    """
    asyncio.run(process_document_async(document_id, file_path))
