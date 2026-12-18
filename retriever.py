"""Markdown section retrieval using BM25 with Chinese character bigrams."""
from collections import Counter
from dataclasses import dataclass
from math import log
from pathlib import Path
import re
from config import KNOWLEDGE_DIR

STOP = {"什么", "怎么", "为什么", "为何", "是否", "如何", "请问", "介绍", "一下",
        "什么是", "的是", "是什么", "这个", "那个", "可以", "请你", "是什", "为什",
        "么是", "的区", "区别", "有关", "关于", "之间", "有哪", "哪些", "多少",
        "what", "is", "the", "a", "an", "of", "and", "how", "why"}

def tokenize(text):
    tokens = []
    for word in re.findall(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+", text.lower()):
        if re.fullmatch(r"[\u3400-\u9fff]+", word):
            tokens.extend(word[i:i+2] for i in range(len(word)-1))
            if len(word) == 1:
                tokens.append(word)
        else:
            tokens.append(word)
    return [token for token in tokens if token not in STOP]

@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    section: str
    path: str
    url: str
    text: str

    def citation(self):
        return {"id": self.id, "title": self.title, "section": self.section,
                "path": self.path, "url": self.url, "excerpt": self.text[:280]}

def load_chunks(root=KNOWLEDGE_DIR):
    result = []
    root = Path(root)
    for path in sorted(root.rglob("*.md")):
        if path.is_symlink():
            continue
        text = path.read_text(encoding="utf-8")
        metadata = {}
        if text.startswith("---\n"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                for line in parts[1].splitlines():
                    if ":" in line:
                        key, value = line.split(":", 1)
                        metadata[key.strip()] = value.strip()
                text = parts[2]
        title = metadata.get("title", path.stem)
        url = metadata.get("source_url", "")
        if not url.startswith("https://"):
            url = ""
        # Treat headings as chunk boundaries; skip navigation/reference sections.
        headers = []
        section = title
        body = []
        def flush():
            content = "\n".join(body).strip()
            if not content or "参考资料" in section or "关键词" in section:
                return
            # Use overlapping character windows for unusually long sections.
            for start in range(0, len(content), 600):
                piece = content[start:start+720].strip()
                if piece:
                    result.append(Chunk(f"K{len(result)+1:03}", title, section,
                                        path.relative_to(root).as_posix(), url, piece))
                if start+720 >= len(content):
                    break
        for line in text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if match:
                flush()
                body.clear()
                level = len(match.group(1))
                headers = [(n, name) for n, name in headers if n < level]
                headers.append((level, match.group(2).strip()))
                section = " / ".join(name for n, name in headers)
            else:
                body.append(line)
        flush()
    return result

class Retriever:
    def __init__(self, root=KNOWLEDGE_DIR):
        self.chunks = load_chunks(root)
        self.document_count = len({c.path for c in self.chunks})
        self.counts = [Counter(tokenize(c.title + " " + c.section + " " + c.text))
                       for c in self.chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg = sum(self.lengths) / max(1, len(self.counts)) or 1
        df = Counter()
        for c in self.counts:
            df.update(c.keys())
        n = len(self.chunks)
        self.idf = {t: log(1 + (n-f+0.5)/(f+0.5)) for t, f in df.items()}

    def search(self, query, limit=5):
        tokens = set(tokenize(query))
        if not tokens:
            return []
        scored = []
        for i, counts in enumerate(self.counts):
            matched = tokens & counts.keys()
            if not matched:
                continue
            score = 0.0
            for token in matched:
                tf = counts[token]
                score += self.idf[token] * tf * 2.5 / (tf+1.5*(0.25+0.75*self.lengths[i]/self.avg))
            # Prefer stronger matches to titles and headings, avoiding unrelated generic terms.
            title_tokens = set(tokenize(self.chunks[i].title + " " + self.chunks[i].section))
            score += 0.35 * sum(self.idf.get(t, 0) for t in matched & title_tokens)
            if score >= 0.7:
                scored.append((score, i))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.chunks[i] for _, i in scored[:limit]]
