"""Small DeepSeek client and bounded structured-output recovery (stdlib only)."""
import json
import os
import re
import sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from http.client import HTTPException
import config

class LLMError(RuntimeError):
    pass

# Codes and messages are local constants. Never log payloads, model output,
# exception text, prompts, HTTP headers or credentials.
REASONS = {
    "SCHEMA": "字段格式不符", "JSON": "JSON 解析失败", "EMPTY": "模型返回空内容",
    "LENGTH": "回答被截断", "API_FORMAT": "接口响应结构异常", "CITATION": "引用校验失败",
    "SUBJECT": "天体主体不符", "UNIT": "数值单位异常", "PERIOD": "公转周期单位异常",
    "CANDIDATE": "候选状态有误", "NUMBER": "数值与资料不符", "SUPPORT": "所引片段缺少对应数据",
}


class LLMFormatError(LLMError):
    """A response exists but cannot safely be parsed or validated."""

    def __init__(self, message, code="SCHEMA"):
        super().__init__(message)
        self.code = code if code in REASONS else "SCHEMA"


class EvidenceError(LLMFormatError):
    """Only fixed local validation messages may be sent back to the model."""


def parse_object(raw):
    """Accept one JSON object, optionally enclosed in one complete code fence."""
    if not isinstance(raw, str) or not raw.strip():
        raise LLMFormatError("缺少 JSON 正文。", "EMPTY")
    raw = raw.strip().lstrip("\ufeff")
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", raw, re.I | re.S)
    if fenced:
        raw = fenced.group(1)
    def distinct_pairs(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj
    try:
        data = json.loads(raw, object_pairs_hook=distinct_pairs)
        json.dumps(data, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise LLMFormatError("无法解析 JSON 正文。", "JSON") from None
    if not isinstance(data, dict):
        raise LLMFormatError("预期一个 JSON 对象。")
    return data


class StructuredSession:
    """At most one additional API call shared by classification and answer."""
    def __init__(self, client):
        self.client = client
        self.remaining = 1

    def request(self, system, payload, validator, max_tokens, stage):
        user = json.dumps(payload, ensure_ascii=False)
        while True:
            try:
                return validator(self.client(system, user, max_tokens=max_tokens))
            except LLMFormatError as exc:
                if os.getenv("ASTRA_DEBUG") == "1":
                    action = "retry" if self.remaining else "exhausted"
                    label = "answer" if stage == "回答" else "gate"
                    print(f"[ASTRA] stage={label} code={exc.code} action={action}", file=sys.stderr)
                if self.remaining <= 0:
                    raise LLMFormatError(f"{stage}阶段{REASONS[exc.code]}（{exc.code}），请稍后重试。",
                                         exc.code) from None
                self.remaining -= 1
                system += ("\n上一份输出未通过校验。仅返回一个完整的 JSON 对象，保持原领域限制。"
                           "不要加代码围栏或额外文字。")
                if stage != "回答":
                    system += "只输出 decision 和允许时的 query 字段。"
                elif isinstance(exc, EvidenceError):
                    system += "请按证据更正，无法确定时省略有疑问的数值。" + str(exc)
                elif exc.code == "CITATION":
                    system += "引用只放在 citations 数组，逐字使用 evidence 中的 ID。正文不含 ID 或网址。"
                else:
                    system += "核对 status、basis、answer、citations 字段。正文控制在 150 字内，避免截断。"


def complete(system, user, max_tokens=1500):
    try:
        key = config.get_api_key()
    except RuntimeError as exc:
        raise LLMError(str(exc)) from None
    payload = {
        "model": config.MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    request = Request(config.API_URL, data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=config.TIMEOUT) as response:
            data = json.loads(response.read())
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise LLMFormatError("JSON 输出达到长度限制。", "LENGTH")
        if choice.get("finish_reason") == "content_filter":
            raise LLMError("模型未能返回可用回答。")
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise LLMFormatError("模型返回空正文。", "EMPTY")
        return content.strip()
    except HTTPError as exc:
        raise LLMError(f"DeepSeek 请求失败（HTTP {exc.code}），请检查账户、模型和余额。") from None
    except (URLError, TimeoutError, OSError, HTTPException):
        raise LLMError("无法连接 DeepSeek，请检查网络后重试。") from None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise LLMFormatError("DeepSeek 返回了无法解析的结果。", "API_FORMAT") from None
