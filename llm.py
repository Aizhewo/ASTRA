"""Small DeepSeek client using only Python's standard library."""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import config

class LLMError(RuntimeError):
    pass

def complete(system, user, max_tokens=900):
    try:
        key = config.get_api_key()
    except RuntimeError as exc:
        raise LLMError(str(exc)) from None
    payload = {
        "model": config.MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "thinking": {"type": "disabled"},
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    request = Request(config.API_URL, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=config.TIMEOUT) as response:
            data = json.loads(response.read())
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError
        return content.strip()
    except HTTPError as exc:
        raise LLMError(f"DeepSeek 请求失败（HTTP {exc.code}），请检查账户、模型和余额。") from None
    except (URLError, TimeoutError, OSError):
        raise LLMError("无法连接 DeepSeek，请检查网络后重试。") from None
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMError("DeepSeek 返回了无法解析的结果，请重试。") from None
