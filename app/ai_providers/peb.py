"""PEB Steel Ollama Proxy Provider — NDJSON streaming format"""
import json
import os
from typing import Dict, Any, List
import httpx
from .base import AIProvider, ProviderError

_API_URL = "https://supabase.pebsteel.com/functions/v1/ollama-proxy"


class PebProvider(AIProvider):

    @property
    def name(self) -> str:
        return "peb"

    def test_connection(self) -> bool:
        try:
            import requests
            r = requests.post(
                _API_URL,
                headers={
                    "Authorization": f"Bearer {self.config.get('api_key', '')}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.config.get("model", "qwen3.6:35b"),
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
                timeout=10,
            )
            return r.status_code == 200
        except Exception:
            return False

    async def generate_chat_stream(self, prompt: str, context: str, history: List[Dict[str, str]]):
        api_key = self.config.get("api_key", "")
        model = self.config.get("model", "qwen3.6:35b")

        system_content = (
            "Bạn là trợ lý nội bộ doanh nghiệp. Chỉ trả lời dựa trên tài liệu được cung cấp.\n"
            "QUY TẮC:\n"
            "1. Chỉ dùng thông tin trong tài liệu bên dưới.\n"
            "2. Nếu không có thông tin, trả lời: 'Tôi không tìm thấy thông tin này trong tài liệu nội bộ.'\n"
            "3. Trả lời bằng ngôn ngữ của người dùng.\n\n"
            f"TÀI LIỆU NỘI BỘ:\n{context}"
        )

        messages = [{"role": "system", "content": system_content}]
        for msg in history:
            messages.append({
                "role": "assistant" if msg["role"] == "model" else msg["role"],
                "content": msg["content"],
            })
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "temperature": 0.2,
            "top_p": 0.9,
            "messages": messages,
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST",
                    _API_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                ) as response:
                    if response.status_code == 429:
                        raise ProviderError("Rate limited", code="RATE_LIMITED")
                    if response.status_code == 401:
                        raise ProviderError("Invalid API key", code="TOKEN_INVALID")
                    if response.status_code != 200:
                        body = await response.aread()
                        raise ProviderError(
                            f"API error {response.status_code}: {body.decode()}",
                            code="API_ERROR",
                        )

                    # PEB trả về OpenAI SSE format: "data: {...}\n" hoặc "data: [DONE]\n"
                    # chunk: {"choices": [{"delta": {"content": "..."}, "finish_reason": null}]}
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data: "):
                            continue
                        payload = line[6:]  # strip "data: "
                        if payload == "[DONE]":
                            break
                        try:
                            data = json.loads(payload)
                            delta = data.get("choices", [{}])[0].get("delta", {})
                            text = delta.get("content", "")
                            if text:
                                yield text
                        except (json.JSONDecodeError, KeyError, IndexError):
                            pass

        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"Connection error: {e}", code="CONNECTION_ERROR")

    async def embed_text(self, text: str) -> List[float]:
        raise NotImplementedError("PEB provider does not support embeddings")

    async def evaluate(self, jd_text: str, cv_text: str, criteria: list = None, custom_prompt: str = None) -> Dict[str, Any]:
        raise NotImplementedError("PEB provider does not support CV evaluation")
