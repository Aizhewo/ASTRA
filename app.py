"""Local-only browser interface; run with python app.py."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from config import HOST, PORT, ROOT, MAX_REQUEST_BYTES
from agent import Astra

ASSETS = {"/": ("templates/index.html", "text/html; charset=utf-8"),
          "/static/style.css": ("static/style.css", "text/css; charset=utf-8"),
          "/static/app.js": ("static/app.js", "text/javascript; charset=utf-8")}

def make_handler(astra):
    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(content)
        def send_json(self, status, data):
            self.send_content(status, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                              "application/json; charset=utf-8")
        def local_host(self):
            return self.headers.get("Host", "") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        def do_GET(self):
            if not self.local_host():
                return self.send_json(403, {"error": "仅允许本地访问"})
            if self.path == "/api/status":
                return self.send_json(200, {"documents": astra.retriever.document_count,
                                            "chunks": len(astra.retriever.chunks)})
            if self.path not in ASSETS:
                return self.send_json(404, {"error":"页面不存在"})
            file, mime = ASSETS[self.path]
            return self.send_content(200, (ROOT / file).read_bytes(), mime)
        def do_POST(self):
            if not self.local_host():
                return self.send_json(403, {"error": "仅允许本地访问"})
            if self.path != "/api/chat":
                return self.send_json(404, {"error": "接口不存在"})
            if self.headers.get_content_type() != "application/json":
                return self.send_json(415, {"error": "需要 JSON 请求"})
            if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{self.server.server_port}",
                                                    f"http://localhost:{self.server.server_port}"):
                return self.send_json(403, {"error": "不允许跨站请求"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError
            except (ValueError, UnicodeError):
                return self.send_json(400, {"error":"请求格式或长度不正确"})
            response = astra.ask(data.get("question"), data.get("previous", ""), data.get("history"))
            return self.send_json(400 if response["status"] == "invalid" else 200, response)
        def log_message(self, format, *args):
            # Do not log user queries or credentials.
            pass
    return Handler

def main():
    agent = Astra()
    print(f"ASTRA · 星知 | {agent.retriever.document_count} 份文档，{len(agent.retriever.chunks)} 个知识片段")
    print(f"请在浏览器打开 http://{HOST}:{PORT} （Ctrl+C 停止）", flush=True)
    server = ThreadingHTTPServer((HOST, PORT), make_handler(agent))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nASTRA 已停止。")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
