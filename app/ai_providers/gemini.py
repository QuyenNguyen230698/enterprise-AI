"""Google Gemini AI Provider"""
import requests
import json
from typing import Dict, Any
from .base import AIProvider


class GeminiProvider(AIProvider):
    """Google Gemini AI provider"""

    @property
    def name(self) -> str:
        return "gemini"

    def test_connection(self) -> bool:
        """Test Gemini API connection"""
        try:
            api_key = self.config.get('api_key', '')
            if not api_key:
                return False

            url = f"https://generativelanguage.googleapis.com/v1/models?key={api_key}"
            response = requests.get(url, timeout=5)
            return response.status_code == 200
        except:
            return False

    async def evaluate(self, jd_text: str, cv_text: str, criteria: list[str] = None, custom_prompt: str = None) -> Dict[str, Any]:
        """Evaluate using Gemini"""
        api_key = self.config.get('api_key', '')
        model = self.config.get('model', 'gemini-1.5-flash')

        if not api_key:
            return self._get_fallback_evaluation("API key not configured")

        # Truncate texts
        jd_truncated = jd_text[:4000] if len(jd_text) > 4000 else jd_text
        cv_truncated = cv_text[:6000] if len(cv_text) > 6000 else cv_text
        
        # Build Criteria Text
        criteria_text = ""
        if criteria and len(criteria) > 0:
            tags_str = "\n".join([f"- {t}" for t in criteria])
            criteria_text = f"\nKEY CRITERIA / TAGS (MUST HAVE):\n{tags_str}\n\nIMPORTANT: Use these tags to filter candidates. If they miss critical tags, penalize the score."
        
        # Add custom prompt if provided
        if custom_prompt and custom_prompt.strip():
            criteria_text += f"\n\nADDITIONAL REQUIREMENTS FROM RECRUITER:\n{custom_prompt.strip()}\n\nPlease carefully consider these additional requirements in your evaluation."

        prompt = f"""You are a strict technical recruiter. Analyze the CV against the JD.

JOB DESCRIPTION:
{jd_truncated}

{criteria_text}

CANDIDATE CV:
{cv_truncated}

EVALUATION RULES:
1. If the candidate's core technology stack (e.g., Java vs Python, React vs Angular) does NOT match the JD, the 'technical_skills_score' MUST be between 0 and 2.
2. If the candidate lacks the required years of experience, 'experience_score' MUST be between 0 and 4.
3. If the candidate is irrelevant (e.g., Sales apply for Dev), the 'score' (Overall) MUST be between 0 and 2.
4. Do NOT give high scores (4-10) for "potential" if the hard skills are missing. Be strict.

Provide output in this JSON format ONLY:
{{
    "score": <number 0-10, overall fit>,
    "technical_skills_score": <number 0-10>,
    "experience_score": <number 0-10>,
    "culture_fit_score": <number 0-10>,
    "soft_skills_score": <number 0-10>,
    "strengths": "<3-5 key strengths>",
    "weaknesses": "<critical missing skills or mismatches>",
    "justification": "<Explain WHY the score is low/high. Check tech stack match.>",
    "recommendation": "<RECOMMEND / CONSIDER / REJECT>"
}}"""

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

        try:
            response = requests.post(
                url,
                headers={"X-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "contents": [{
                        "parts": [{
                            "text": prompt
                        }]
                    }],
                    "generationConfig": {
                        "temperature": 0.3,
                        "maxOutputTokens": 1000
                    }
                },
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                # Extract text from Gemini response
                try:
                    text = result['candidates'][0]['content']['parts'][0]['text']
                    return self._parse_response(text)
                except (KeyError, IndexError):
                    return self._get_fallback_evaluation("Invalid response format")
            else:
                from .base import ProviderError
                if response.status_code == 429:
                    raise ProviderError("Rate limited", code="RATE_LIMITED")
                elif response.status_code == 403:
                    raise ProviderError("Token revoked/invalid", code="TOKEN_INVALID")
                elif response.status_code == 400:
                    raise ProviderError("Bad request", code="BAD_REQUEST")
                return self._get_fallback_evaluation(f"API error: {response.status_code}")

        except Exception as e:
            from .base import ProviderError
            if isinstance(e, ProviderError):
                raise e
            return self._get_fallback_evaluation(str(e))

    async def generate_chat_stream(self, prompt: str, context: str, history: list[Dict[str, str]]):
        api_key = self.config.get('api_key', '')
        model = self.config.get('model', 'gemini-flash-latest')
        
        # Format conversation history
        contents = []
        
        # Thêm hướng dẫn và context vào tin nhắn đầu tiên
        instruction = f"You are a professional Enterprise Assistant. Use the following internal documentation to answer user questions. \nSTRICT RULES:\n1. ONLY use information from the provided context.\n2. If the answer is not in the context, say: 'Tôi không tìm thấy thông tin này trong tài liệu nội bộ.'\n3. Do NOT repeat the context in your response.\n4. Answer in the same language as the user's question.\n\nINTERNAL CONTEXT:\n{context}"
        
        contents.append({"role": "user", "parts": [{"text": instruction}]})
        contents.append({"role": "model", "parts": [{"text": "Understood. I will strictly follow the provided documentation and rules."}]})

        for msg in history:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
            
        # Add the latest user prompt
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
        
        import httpx
        from .base import ProviderError
        
        try:
            async with httpx.AsyncClient() as client:
                async with client.stream(
                    "POST", 
                    url, 
                    headers={"X-goog-api-key": api_key, "Content-Type": "application/json"},
                    json={
                        "contents": contents,
                        "generationConfig": {
                            "temperature": 0.2,
                            "topP": 0.8,
                            "topK": 40,
                            "maxOutputTokens": 2048,
                        }
                    },
                    timeout=60.0
                ) as response:
                    
                    if response.status_code != 200:
                        if response.status_code == 429:
                            raise ProviderError("Rate limited", code="RATE_LIMITED")
                        elif response.status_code == 403:
                            raise ProviderError("Token revoked/invalid", code="TOKEN_INVALID")
                        else:
                            error_text = await response.aread()
                            raise ProviderError(f"API Error {response.status_code}: {error_text.decode()}", code="API_ERROR")
                            
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                                if "candidates" in data and len(data["candidates"]) > 0:
                                    parts = data["candidates"][0]["content"]["parts"]
                                    for part in parts:
                                        if "text" in part:
                                            yield part["text"]
                            except json.JSONDecodeError:
                                pass
        except Exception as e:
            if isinstance(e, ProviderError):
                raise e
            raise ProviderError(f"Connection error: {str(e)}", code="CONNECTION_ERROR")

    async def embed_text(self, text: str) -> list[float]:
        from google import genai
        from google.genai import types
        api_key = self.config.get('api_key', '')

        try:
            client = genai.Client(api_key=api_key)
            result = client.models.embed_content(
                model="models/text-embedding-004",
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="retrieval_document",
                    output_dimensionality=768,
                ),
            )
            return result.embeddings[0].values
        except Exception as e:
            try:
                client = genai.Client(api_key=api_key)
                result = client.models.embed_content(
                    model="models/gemini-embedding-001",
                    contents=text,
                    config=types.EmbedContentConfig(task_type="retrieval_document"),
                )
                emb = result.embeddings[0].values
                if len(emb) >= 768:
                    return emb[:768]
                return list(emb) + [0.0] * (768 - len(emb))
            except Exception as e2:
                raise RuntimeError(
                    f"Gemini embedding failed (primary: {e}; fallback: {e2})"
                )

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse Gemini response"""
        try:
            # Try direct JSON parse
            return json.loads(response_text)
        except:
            pass

        # Try to find JSON in response
        try:
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(response_text[start:end])
        except:
            pass

        return self._get_fallback_evaluation("Failed to parse response")

    def _get_fallback_evaluation(self, error_msg: str) -> Dict[str, Any]:
        """Return fallback evaluation"""
        return {
            "score": 5,
            "strengths": "Unable to analyze - Gemini unavailable",
            "weaknesses": "Unable to analyze - Gemini unavailable",
            "justification": f"Automatic evaluation failed: {error_msg}",
            "recommendation": "CONSIDER",
            "error": error_msg
        }
