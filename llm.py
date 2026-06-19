import requests
import json
import logging
import time
import math
from config import NVIDIA_API_KEY, NVIDIA_MODEL

logger = logging.getLogger("agent.llm")

class LLMClient:
    def __init__(self, api_key: str = None, model: str = None, embed_model: str = None, max_retries: int = 3):
        self.api_key = api_key or NVIDIA_API_KEY
        self.model = model or NVIDIA_MODEL
        self.chat_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.embed_url = "https://integrate.api.nvidia.com/v1/embeddings"
        self.embed_model = embed_model or "nvidia/nv-embed-v1"
        self.max_retries = max_retries

    def complete(self, messages: list, temperature: float = 0.2, max_tokens: int = 4096, json_mode: bool = False) -> str:
        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY is not set. Please set it in your environment or .env file.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Sending request to Nvidia NIM with model {self.model} (attempt {attempt + 1}/{self.max_retries})")
                response = requests.post(self.chat_url, headers=headers, json=payload, timeout=60)

                if response.status_code == 429:
                    wait = 2 ** attempt
                    logger.warning(f"Rate limited. Retrying in {wait}s (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait)
                    continue

                if response.status_code != 200:
                    logger.error(f"Nvidia NIM API returned status code {response.status_code}: {response.text}")
                    raise RuntimeError(f"Nvidia NIM error {response.status_code}: {response.text}")

                result = response.json()
                msg = result["choices"][0]["message"]
                content = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
                if not content:
                    raise RuntimeError(f"Nvidia NIM API returned choices but message content was null or None: {json.dumps(result)}")
                return content
            except (requests.ConnectionError, requests.Timeout) as e:
                last_exception = e
                wait = 2 ** attempt
                logger.warning(f"Connection error: {e}. Retrying in {wait}s (attempt {attempt + 1}/{self.max_retries})")
                time.sleep(wait)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(f"API error: {e}. Retrying in {wait}s (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait)

        logger.exception("Failed to query LLM after all retries")
        raise last_exception or RuntimeError("LLM query failed after all retries")

    def embed(self, texts: list[str], input_type: str = "passage") -> list[list[float]]:
        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY is not set.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

        payload = {
            "input": texts,
            "model": self.embed_model,
            "input_type": input_type
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(self.embed_url, headers=headers, json=payload, timeout=30)
                if response.status_code != 200:
                    raise RuntimeError(f"Nvidia embedding error {response.status_code}: {response.text}")
                result = response.json()
                return [item["embedding"] for item in result["data"]]
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                logger.warning(f"Embedding API failed after {self.max_retries} retries: {e}")
                return []

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def generate_json(self, system_prompt: str, user_prompt: str, schema_instruction: str = "") -> dict:
        """Helper to call LLM and return parsed JSON with robust error correction."""
        messages = [
            {"role": "system", "content": system_prompt + "\n" + schema_instruction},
            {"role": "user", "content": user_prompt}
        ]
        
        response_text = self.complete(messages, temperature=0.1, json_mode=True)
        
        # Helper to clean raw control characters inside JSON strings
        def clean_control_chars_in_json(s: str) -> str:
            result = []
            in_string = False
            escape = False
            for char in s:
                if char == '"' and not escape:
                    in_string = not in_string
                    result.append(char)
                elif in_string:
                    if char == '\\' and not escape:
                        escape = True
                        result.append(char)
                    else:
                        if char == '\n':
                            result.append('\\n')
                        elif char == '\r':
                            result.append('\\r')
                        elif char == '\t':
                            result.append('\\t')
                        else:
                            result.append(char)
                        escape = False
                else:
                    result.append(char)
                    escape = False
            return "".join(result)

        # 1. Try direct parsing
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass

        # 2. Strip markdown codeblock backticks if present
        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```"):
            first_newline = cleaned_text.find("\n")
            if first_newline != -1:
                cleaned_text = cleaned_text[first_newline:].strip()
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3].strip()

        try:
            return json.loads(cleaned_text)
        except json.JSONDecodeError:
            pass

        # 3. Search for outermost matching braces with cleaning
        logger.warning("Failed to decode JSON directly, attempting robust extraction and cleanup")
        start = 0
        while True:
            start_idx = cleaned_text.find("{", start)
            if start_idx == -1:
                break
                
            end = len(cleaned_text)
            while True:
                end_idx = cleaned_text.rfind("}", start_idx, end)
                if end_idx == -1 or end_idx <= start_idx:
                    break
                    
                candidate = cleaned_text[start_idx:end_idx+1]
                # Try raw
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
                
                # Try cleaning control characters inside quotes
                cleaned_candidate = clean_control_chars_in_json(candidate)
                try:
                    return json.loads(cleaned_candidate)
                except json.JSONDecodeError:
                    pass
                
                end = end_idx
            start = start_idx + 1

        raise RuntimeError(f"LLM did not return valid JSON. Raw output: {response_text}")

