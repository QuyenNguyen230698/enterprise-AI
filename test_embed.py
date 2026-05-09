import requests
import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
url = f"https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent"
response = requests.post(
    url,
    headers={"X-goog-api-key": key, "Content-Type": "application/json"},
    json={"model": "models/text-embedding-004", "content": {"parts": [{"text": "hello"}]}}
)
vals = response.json().get('embedding', {}).get('values', [])
print("Dimension:", len(vals))
