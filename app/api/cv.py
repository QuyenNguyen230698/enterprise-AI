"""CV Analysis API — nhận PDF upload, extract text, gọi AI phân tích ứng viên."""
import os
import json
import fitz  # PyMuPDF
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import Optional
from fastapi import Depends, Security
from app.core.security import require_permission

def get_current_recruitment_user(user=Depends(require_permission("Recruitment"))):
    return user

router = APIRouter()

# ─── Providers ────────────────────────────────────────────────────────────────

def _build_cv_provider(provider_key: str):
    from app.ai_providers.gemini import GeminiProvider
    from app.ai_providers.chatgpt import ChatGPTProvider
    from app.ai_providers.peb import PebProvider

    gemini_key = os.getenv("GEMINI_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    peb_key = os.getenv("PEB_API_KEY", "")
    peb_model = os.getenv("PEB_MODEL", "qwen3:30b")

    providers = {}
    if gemini_key:
        providers["gemini"] = GeminiProvider({"api_key": gemini_key, "model": "gemini-2.0-flash"})
    if openai_key:
        providers["openai"] = ChatGPTProvider({"api_key": openai_key, "model": "gpt-4o-mini"})
    if peb_key:
        providers["peb"] = PebProvider({"api_key": peb_key, "model": peb_model})

    if not providers:
        raise HTTPException(status_code=503, detail="Không có AI provider nào được cấu hình")

    if provider_key and provider_key in providers:
        return providers[provider_key]

    # fallback: ưu tiên gemini → openai → peb
    for key in ["gemini", "openai", "peb"]:
        if key in providers:
            return providers[key]


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes. Falls back to OCR if PDF is image-based."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        text = text.strip()
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Không thể đọc file PDF: {e}")

    if len(text) >= 50:
        return text

    # PDF là ảnh scan — fallback OCR
    try:
        import tempfile, os
        from pdf2image import convert_from_bytes
        import pytesseract

        images = convert_from_bytes(pdf_bytes, dpi=200)
        ocr_parts = []
        for img in images:
            ocr_parts.append(pytesseract.image_to_string(img, lang="vie+eng"))
        return "\n".join(ocr_parts).strip()
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"OCR thất bại: {e}")


# ─── CV Analyze prompt ─────────────────────────────────────────────────────────

def _build_cv_prompt(cv_text: str, position: Optional[str], notes: Optional[str]) -> str:
    position_line = f"Vị trí ứng tuyển: **{position}**" if position else "Vị trí ứng tuyển: Chưa xác định"
    notes_line = f"\nYêu cầu bổ sung từ nhà tuyển dụng:\n{notes}" if notes else ""

    return f"""Bạn là chuyên gia HR cấp cao. Hãy phân tích CV ứng viên dưới đây và trả kết quả theo định dạng JSON chính xác.

{position_line}{notes_line}

NỘI DUNG CV:
{cv_text[:8000]}

Yêu cầu đánh giá nghiêm túc. Trả về JSON với cấu trúc sau (không thêm text ngoài JSON):
{{
  "candidate_name": "<Tên ứng viên, nếu không có thì 'Không rõ'>",
  "candidate_email": "<Email ứng viên nếu có>",
  "candidate_phone": "<SĐT nếu có>",
  "score": <Điểm tổng thể 0-10>,
  "scores": {{
    "technical": <Điểm kỹ năng kỹ thuật 0-10>,
    "experience": <Điểm kinh nghiệm 0-10>,
    "soft_skills": <Điểm kỹ năng mềm 0-10>,
    "education": <Điểm học vấn 0-10>
  }},
  "recommendation": "<RECOMMEND | CONSIDER | REJECT>",
  "summary": "<Tóm tắt ngắn 2-3 câu về ứng viên>",
  "strengths": ["<điểm mạnh 1>", "<điểm mạnh 2>", "<điểm mạnh 3>"],
  "weaknesses": ["<điểm yếu 1>", "<điểm yếu 2>"],
  "skills": ["<kỹ năng 1>", "<kỹ năng 2>", "..."],
  "experience_years": <Số năm kinh nghiệm ước tính>,
  "education_level": "<Bằng cấp cao nhất>",
  "justification": "<Lý do chi tiết cho điểm số và recommendation>"
}}"""


# ─── Endpoint ─────────────────────────────────────────────────────────────────

@router.post("/analyze")
async def analyze_cv(
    file: UploadFile = File(...),
    provider: Optional[str] = Form(None),
    position: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
    user: dict = Depends(get_current_recruitment_user),
):
    """Nhận file PDF CV, trả về phân tích AI chi tiết."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ chấp nhận file PDF")

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File vượt quá 10MB")

    cv_text = _extract_pdf_text(content)
    if not cv_text or len(cv_text.strip()) < 50:
        raise HTTPException(status_code=422, detail="Không thể đọc nội dung từ file PDF (có thể là ảnh scan)")

    ai_provider = _build_cv_provider(provider or "")
    prompt = _build_cv_prompt(cv_text, position, notes)

    try:
        # Gọi trực tiếp qua generate_chat_stream nếu evaluate không phù hợp format
        result_text = ""
        async for chunk in ai_provider.generate_chat_stream(prompt, "", []):
            result_text += chunk

        # Parse JSON từ response
        start = result_text.find("{")
        end = result_text.rfind("}") + 1
        if start == -1 or end <= start:
            raise ValueError("Không tìm thấy JSON trong response")

        result = json.loads(result_text[start:end])
        result["provider_used"] = getattr(ai_provider, "name", provider or "unknown")
        result["filename"] = file.filename
        return JSONResponse(content=result)

    except json.JSONDecodeError as e:
        raise HTTPException(status_code=502, detail=f"AI trả về dữ liệu không hợp lệ: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Lỗi AI provider: {e}")


@router.get("/providers")
async def list_providers(user: dict = Depends(get_current_recruitment_user)):
    """Trả về danh sách AI provider đang được cấu hình."""
    available = []
    if os.getenv("GEMINI_API_KEY"):
        available.append({"key": "gemini", "label": "Gemini (Google)", "model": "gemini-2.0-flash"})
    if os.getenv("OPENAI_API_KEY"):
        available.append({"key": "openai", "label": "GPT-4o Mini (OpenAI)", "model": "gpt-4o-mini"})
    if os.getenv("PEB_API_KEY"):
        model = os.getenv("PEB_MODEL", "qwen3:30b")
        available.append({"key": "peb", "label": f"PEB ({model})", "model": model})
    return available
