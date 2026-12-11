"""Local web UI and JSON API.

The server intentionally binds to ``127.0.0.1`` by default and has no
authentication, so everything here is written to be safe on a single-user
machine:

* request bodies are size-capped and validated before use,
* uploads are reduced to a safe basename inside ``paths.DATA_DIR``,
* conversation ids are matched against a strict pattern,
* only one training job and one generation at a time run in-process,
* the UI itself never uses ``innerHTML``.

Endpoints
---------
``GET  /``                  the single-page UI
``GET  /api/meta``          presets and uploadable/trainable files
``GET  /api/model``         the checkpoint that would be served
``GET  /api/status``        training state and live log
``GET  /api/chats``         saved conversations
``GET  /api/chats/<id>``    one conversation
``POST /api/chats/save``    create/update a conversation
``POST /api/chats/rename``  rename a conversation
``DELETE /api/chats/<id>``  delete a conversation
``GET  /api/rag``           indexes and candidate sources
``POST /api/rag/build``     build a BM25 index
``POST /api/rag/search``    search an index
``POST /api/chat``          one Q/A turn
``POST /api/generate``      raw continuation
``POST /api/train``         start background training
``POST /api/upload``        upload corpus files
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from . import console, paths
from .chats import chats_delete, chats_list, chats_load, chats_rename, chats_save
from .checkpoints import choose_checkpoint, scan_checkpoints
from .config import GPTConfig, PRESETS, param_count, preset_meta
from .console import say
from .data import SUPPORTED_EXTS
from .hardware import hw_profile
from .inference import chat_reply, do_generate
from .rag import rag_build, rag_list, rag_load, rag_query_hint, rag_sources, rag_snippet
from .train import train

MAX_JSON = 2 * 1024 * 1024
MAX_UPLOAD = 200 * 1024 * 1024
MAX_UPLOAD_FILES = 32
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

STATE_LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()
TRAIN = {"running": False, "error": None, "started": 0.0, "path": None}

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._()\[\]가-힣 -]+")
_SAFE_TRAIN = re.compile(r"[^A-Za-z0-9_.-]+")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _clamp(value, low, high, default):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _clamp_float(value, low, high, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def list_data_files(limit: int = 500) -> list[str]:
    """Relative paths of trainable files under the data directory."""
    root = os.path.abspath(paths.DATA_DIR)
    if not os.path.isdir(root):
        return []
    found: list[str] = []
    for dirpath, dirs, files in os.walk(root):
        depth = os.path.relpath(dirpath, root).count(os.sep)
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and d not in ("__pycache__", ".corpus-cache")
            and depth < 2
        )
        for name in sorted(files):
            if name.startswith(".") or name.endswith((".tmp", ".npy", ".manifest.json")):
                continue
            if os.path.splitext(name)[1].lower() not in SUPPORTED_EXTS:
                continue
            rel = os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/")
            found.append(rel)
            if len(found) >= limit:
                return found
    return found


def _resolve_data(value) -> str:
    """Map a UI value to a path inside the data directory."""
    text = str(value or "__all__").strip()
    if text in ("", "__all__"):
        if not os.path.isdir(paths.DATA_DIR):
            raise ValueError("data 폴더가 없습니다 — 먼저 파일을 올리거나 직접 만드세요")
        return paths.DATA_DIR
    if os.path.isabs(text):
        raise ValueError("절대 경로는 허용되지 않습니다")
    root = os.path.abspath(paths.DATA_DIR)
    candidate = os.path.abspath(os.path.join(root, text.replace("/", os.sep)))
    if candidate != root and not candidate.startswith(root + os.sep):
        raise ValueError("data 폴더 밖의 경로는 허용되지 않습니다")
    if not os.path.isfile(candidate):
        raise ValueError(f"파일을 찾을 수 없습니다: {text}")
    return candidate


def _safe_upload_name(name: str) -> str:
    name = os.path.basename(str(name).replace("\\", "/")).strip()
    if not name or name in (".", ".."):
        raise ValueError("잘못된 파일 이름입니다")
    name = _SAFE_NAME.sub("_", name)
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(
            f"지원하지 않는 형식입니다: {ext or '(확장자 없음)'} "
            f"— {', '.join(sorted(SUPPORTED_EXTS))} 중 하나를 올리세요"
        )
    if not stem:
        stem = "upload"
    return stem[:120] + ext


def _free_path(directory: str, name: str) -> str:
    stem, ext = os.path.splitext(name)
    candidate = os.path.join(directory, name)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}-{counter}{ext}")
        counter += 1
    return candidate


def _parse_multipart(body: bytes, boundary: bytes) -> list[tuple[str, str, bytes]]:
    """Minimal multipart/form-data parser for small local uploads."""
    marker = b"--" + boundary
    parts: list[tuple[str, str, bytes]] = []
    for chunk in body.split(marker):
        chunk = chunk.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue
        headers = {}
        for line in head.split(b"\r\n"):
            key, _, value = line.decode("utf-8", "replace").partition(":")
            headers[key.strip().lower()] = value.strip()
        disposition = headers.get("content-disposition", "")
        match = re.search(r'name="([^"]*)"', disposition)
        if not match:
            continue
        filename = re.search(r'filename="([^"]*)"', disposition)
        parts.append((match.group(1), filename.group(1) if filename else "", data))
    return parts


def _model_info() -> dict:
    hw = hw_profile()
    metas = scan_checkpoints(hw)
    pick = choose_checkpoint(metas, hw["mem_bytes"] * 0.6)
    info = {
        "device": hw["name"],
        "device_type": hw["device"],
        "count": len(metas),
        "model": None,
    }
    if pick is not None:
        cfg = pick["config"]
        info["model"] = {
            "name": os.path.splitext(os.path.basename(pick["path"]))[0],
            "path": pick["path"],
            "params": pick.get("params") or param_count(cfg, non_embedding=False),
            "arch": cfg.arch,
            "stage": pick.get("stage", "pretrain"),
            "ctx": cfg.block_size,
            "nats": pick.get("nats_per_char"),
        }
    return info


def _presets() -> dict:
    data = {name: preset_meta(name, cfg) for name, cfg in PRESETS.items()}
    demo = PRESETS["cpu-demo"]
    data["auto"] = {
        **demo.to_dict(),
        "name": "auto",
        "params": 0,
        "active_params": 0,
        "desc": "이 기계의 메모리에 맞는 가장 큰 모델 자동 선택",
    }
    data["custom"] = {
        **PRESETS["modern-demo"].to_dict(),
        "name": "custom",
        "params": param_count(PRESETS["modern-demo"]),
        "active_params": param_count(PRESETS["modern-demo"]),
        "desc": "아래에 직접 입력한 층·차원·헤드 사용",
    }
    return data


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _training_args(payload: dict) -> tuple[argparse.Namespace, str]:
    data_path = _resolve_data(payload.get("data", "__all__"))
    preset = str(payload.get("preset") or "auto")
    if preset == "custom":
        preset_for_train = None
    elif preset == "auto":
        preset_for_train = "auto"
    elif preset in PRESETS:
        preset_for_train = preset
    else:
        raise ValueError(f"알 수 없는 프리셋: {preset}")

    n_head = _clamp(payload.get("n_head"), 1, 256, 8)
    n_embd = _clamp(payload.get("n_embd"), n_head, 8192, 256)
    n_embd -= n_embd % n_head  # keep the width divisible by the head count
    n_kv = n_head // 2 if n_head % 2 == 0 else 0

    tokenizer = "bpe" if str(payload.get("tokenizer", "char")).lower() == "bpe" else "char"
    block = _clamp(payload.get("block_size"), 16, 4096, 256)
    batch = _clamp(payload.get("batch"), 1, 512, 16)
    steps = _clamp(payload.get("steps"), 1, 200_000, 1000)
    accum = _clamp(payload.get("accum"), 1, 64, 1)

    args = argparse.Namespace(
        data=data_path,
        preset=preset_for_train,
        n_layer=_clamp(payload.get("n_layer"), 1, 128, 4),
        n_embd=n_embd,
        n_head=n_head,
        n_kv_head=n_kv,
        n_expert=0,
        n_expert_used=2,
        n_shared_expert=0,
        ffn_hidden=0,
        attn="gqa",
        arch="modern",
        n_mtp=0,
        qk_norm=True,
        rope_theta=10000.0,
        kv_rank=0,
        rope_dim=0,
        block_size=block,
        dropout=0.0,
        steps=steps,
        batch_size=batch,
        grad_accum=accum,
        lr=1e-3,
        weight_decay=0.1,
        warmup=min(100, max(1, steps // 10)),
        seed=42,
        device=None,
        amp="auto",
        compile=False,
        tag=None,
        save_every=0,
        tokens_cache=True,
        recursive=True,
        max_file_chars=None,
        pdf_pages=None,
        tokenizer=tokenizer,
        bpe_vocab=512,
        bpe_max_chars=200_000,
        no_data_cap=False,
    )
    label = preset if preset != "custom" else f"custom-{args.n_layer}x{args.n_embd}"
    return args, label


def _start_training(payload: dict) -> tuple[bool, str]:
    try:
        args, label = _training_args(payload)
    except (TypeError, ValueError) as exc:
        return False, str(exc)

    with STATE_LOCK:
        if TRAIN["running"]:
            return False, "이미 학습이 실행 중입니다"
        TRAIN.update(running=True, error=None, started=time.time(), path=args.data)
        console.reset_log()

    def run() -> None:
        try:
            say(f"=== 학습 시작: {label} / {os.path.basename(args.data)} ===")
            out = train(args)
            say(f"=== 학습 완료: {out} ===")
        except SystemExit as exc:
            console.say(f"=== 중지: {exc.code} ===")
            with STATE_LOCK:
                TRAIN["error"] = str(exc.code)
        except BaseException as exc:  # a background thread must never die silently
            console.say(f"=== 오류: {type(exc).__name__}: {exc} ===")
            with STATE_LOCK:
                TRAIN["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with STATE_LOCK:
                TRAIN["running"] = False

    threading.Thread(target=run, daemon=True, name="mygpt-train").start()
    return True, f"학습을 시작했습니다 ({label})"


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "mygpt/0.2"
    protocol_version = "HTTP/1.1"

    # -- plumbing ---------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:
        if os.environ.get("MYGPT_HTTP_LOG"):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def error(self, message, code: int = 400) -> None:
        self.json({"error": str(message)}, code)

    def _read_body(self, limit: int) -> bytes:
        raw = self.headers.get("Content-Length")
        if raw is None:
            raise ValueError("Content-Length가 없습니다")
        try:
            length = int(raw)
        except ValueError as exc:
            raise ValueError("잘못된 Content-Length") from exc
        if length < 0:
            raise ValueError("잘못된 Content-Length")
        if length > limit:
            raise ValueError("요청이 너무 큽니다")
        return self.rfile.read(length) if length else b""

    def _json_body(self, limit: int = MAX_JSON) -> dict:
        raw = self._read_body(limit)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"JSON을 읽을 수 없습니다: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("요청 본문은 JSON 객체여야 합니다")
        return data

    def _path(self) -> str:
        return unquote(urlsplit(self.path).path)

    # -- GET --------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = self._path()
        try:
            if path in ("/", "/index.html"):
                return self._static()
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if path == "/api/health":
                return self.json({"ok": True})
            if path == "/api/meta":
                return self.json({"presets": _presets(), "files": list_data_files()})
            if path == "/api/model":
                return self.json(_model_info())
            if path == "/api/status":
                with STATE_LOCK:
                    running = TRAIN["running"]
                    error = TRAIN["error"]
                    started = TRAIN["started"]
                    target = TRAIN["path"]
                return self.json(
                    {
                        "running": running,
                        "error": error,
                        "log": list(console.WEB_LOG or []),
                        "elapsed": (time.time() - started) if running and started else 0.0,
                        "data": os.path.basename(target) if target else None,
                    }
                )
            if path == "/api/chats":
                return self.json({"chats": chats_list(paths.CHAT_DIR)})
            if path.startswith("/api/chats/"):
                chat = chats_load(paths.CHAT_DIR, path[len("/api/chats/") :])
                if chat is None:
                    return self.error("대화를 찾을 수 없습니다", 404)
                return self.json(chat)
            if path == "/api/rag":
                names = rag_list()
                files = [f for f in list_data_files() if "/" not in f]
                return self.json({"indexes": names, "sources": files})
            return self.error("not found", 404)
        except (ValueError, OSError) as exc:
            return self.error(exc)
        except SystemExit as exc:
            return self.error(exc.code or "사용할 수 있는 체크포인트가 없습니다", 400)
        except Exception as exc:  # pragma: no cover - defensive
            return self.error(f"{type(exc).__name__}: {exc}", 500)

    def _static(self) -> None:
        path = os.path.join(STATIC_DIR, "index.html")
        try:
            with open(path, "rb") as fh:
                body = fh.read()
        except OSError:
            return self.error("UI 파일을 찾을 수 없습니다 (설치가 손상되었습니다)", 500)
        self._send(200, body, "text/html; charset=utf-8")

    # -- POST -------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        path = self._path()
        try:
            if path == "/api/upload":
                return self._upload()
            body = self._json_body()
            if path == "/api/chat":
                return self._chat(body)
            if path == "/api/generate":
                return self._generate(body)
            if path == "/api/rag/search":
                return self._rag_search(body)
            if path == "/api/rag/build":
                return self._rag_build(body)
            if path == "/api/train":
                ok, message = _start_training(body)
                return self.json({"ok": ok, "msg": message} if ok else {"error": message})
            if path == "/api/chats/save":
                return self.json({"id": chats_save(paths.CHAT_DIR, body)})
            if path == "/api/chats/rename":
                ok = chats_rename(paths.CHAT_DIR, body.get("id"), body.get("title", ""))
                return self.json({"ok": ok} if ok else {"error": "이름을 바꿀 수 없습니다"})
            return self.error("not found", 404)
        except ValueError as exc:
            return self.error(exc)
        except OSError as exc:
            return self.error(f"파일 오류: {exc}", 500)
        except SystemExit as exc:
            return self.error(exc.code or "사용할 수 있는 체크포인트가 없습니다", 400)
        except Exception as exc:  # pragma: no cover - defensive
            return self.error(f"{type(exc).__name__}: {exc}", 500)

    # -- DELETE -----------------------------------------------------------

    def do_DELETE(self) -> None:  # noqa: N802
        path = self._path()
        try:
            if path.startswith("/api/chats/"):
                ok = chats_delete(paths.CHAT_DIR, path[len("/api/chats/") :])
                return self.json({"ok": ok} if ok else {"error": "삭제할 수 없습니다"})
            return self.error("not found", 404)
        except Exception as exc:  # pragma: no cover - defensive
            return self.error(f"{type(exc).__name__}: {exc}", 500)

    # -- endpoint implementations ----------------------------------------

    def _chat(self, body: dict) -> None:
        question = str(body.get("q", "")).strip()
        if not question:
            return self.error("질문이 비어 있습니다")
        if len(question) > 4000:
            return self.error("질문이 너무 깁니다 (최대 4000자)")
        history = body.get("history")
        if not isinstance(history, str) or not history:
            history = f"Q: {question}\nA: "
        elif len(history) > 20000:
            history = history[-8000:]
        tokens = _clamp(body.get("tokens"), 1, 1024, 200)
        temp = _clamp_float(body.get("temp"), 0.0, 2.0, 0.8)
        top_k = _clamp(body.get("top_k"), 0, 200, 40) or None
        top_p = _clamp_float(body.get("top_p"), 0.0, 1.0, 0.0) or None
        with MODEL_LOCK:
            new_history, reply = chat_reply(history, tokens, temp, top_k, top_p=top_p)
        return self.json({"reply": reply, "history": new_history})

    def _generate(self, body: dict) -> None:
        prompt = str(body.get("prompt", ""))
        if not prompt.strip():
            return self.error("프롬프트가 비어 있습니다")
        if len(prompt) > 8000:
            return self.error("프롬프트가 너무 깁니다 (최대 8000자)")
        tokens = _clamp(body.get("tokens"), 1, 2048, 200)
        temp = _clamp_float(body.get("temp"), 0.0, 2.0, 0.8)
        top_k = _clamp(body.get("top_k"), 0, 500, 40) or None
        top_p = _clamp_float(body.get("top_p"), 0.0, 1.0, 0.0) or None
        repetition = _clamp_float(body.get("repetition_penalty"), 1.0, 2.0, 1.0)
        seed = body.get("seed")
        seed = int(seed) if isinstance(seed, (int, float)) and not isinstance(seed, bool) else None
        with MODEL_LOCK:
            text = do_generate(
                prompt,
                tokens,
                temp,
                top_k,
                seed=seed,
                top_p=top_p,
                repetition_penalty=repetition,
            )
        return self.json({"text": text})

    def _rag_search(self, body: dict) -> None:
        name = str(body.get("index", "")).strip()
        question = str(body.get("q", "")).strip()
        if not question:
            return self.error("검색어가 비어 있습니다")
        k = _clamp(body.get("k"), 1, 20, 5)
        index = rag_load(name)
        results = index.search(question, k)
        payload = {
            "results": [
                {
                    "src": chunk["src"],
                    "text": rag_snippet(chunk["text"], question, 700),
                    "score": round(float(score), 3),
                }
                for score, chunk in results
            ]
        }
        if not results:
            hint = rag_query_hint(question)
            if hint:
                payload["hint"] = hint
        return self.json(payload)

    def _rag_build(self, body: dict) -> None:
        name = str(body.get("name", "")).strip()
        source = str(body.get("source", "__all__")).strip() or "__all__"
        sources = rag_sources(source)
        if not sources:
            return self.error("색인할 파일이 없습니다 — 먼저 파일을 올리세요")
        pages = body.get("pdf_pages")
        pages = _clamp(pages, 0, 100_000, 0) or None
        max_chars = body.get("max_file_chars")
        max_chars = _clamp(max_chars, 0, 100_000_000, 0) or None
        summary = rag_build(
            sources,
            name,
            size=_clamp(body.get("size"), 100, 4000, 700),
            overlap=_clamp(body.get("overlap"), 0, 1000, 120),
            max_file_chars=max_chars,
            pdf_pages=pages,
            progress=say,
        )
        skipped = summary.get("skipped", [])
        return self.json(
            {
                "name": summary["name"],
                "docs": summary["docs"],
                "chunks": summary["chunks"],
                "chars": summary["chars"],
                "skipped": skipped[:50],
                "skipped_count": len(skipped),
            }
        )

    def _upload(self) -> None:
        ctype = self.headers.get("Content-Type", "")
        match = re.search(r"boundary=([^;]+)", ctype)
        if "multipart/form-data" not in ctype or not match:
            return self.error("multipart/form-data 업로드가 필요합니다")
        boundary = match.group(1).strip().strip('"').encode("utf-8")
        try:
            body = self._read_body(MAX_UPLOAD)
        except ValueError as exc:
            return self.error(str(exc), 413)
        parts = [p for p in _parse_multipart(body, boundary) if p[1]]
        if not parts:
            return self.error("업로드된 파일이 없습니다")
        if len(parts) > MAX_UPLOAD_FILES:
            return self.error(f"한 번에 최대 {MAX_UPLOAD_FILES}개까지 업로드할 수 있습니다")

        paths.ensure_dir(paths.DATA_DIR)
        saved: list[str] = []
        rejected: list[str] = []
        for _field, filename, data in parts:
            try:
                name = _safe_upload_name(filename)
                target = _free_path(paths.DATA_DIR, name)
                tmp = target + ".tmp"
                with open(tmp, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, target)
                saved.append(os.path.basename(target))
            except (ValueError, OSError) as exc:
                rejected.append(f"{filename}: {exc}")
        if not saved:
            return self.error("; ".join(rejected[:5]) or "저장된 파일이 없습니다")
        message = f"{len(saved)}개 파일 저장됨"
        if rejected:
            message += f" / {len(rejected)}개 거부됨"
        return self.json({"files": list_data_files(), "msg": message, "rejected": rejected[:10]})


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------


class _Server(ThreadingHTTPServer):
    """Threaded server that ignores clients hanging up before a request.

    Browsers routinely close speculative/preconnect sockets.  The stdlib
    handler prints a full traceback for each one, which buries real errors;
    a reset from a client that never sent a request is not actionable.
    """

    daemon_threads = True
    _CLIENT_HANGUP = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)

    def handle_error(self, request, client_address) -> None:  # noqa: D401
        exc = sys.exc_info()[1]
        if isinstance(exc, self._CLIENT_HANGUP):
            return
        super().handle_error(request, client_address)


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    host = host or "127.0.0.1"
    port = int(port)
    console.reset_log()
    httpd = _Server((host, port), Handler)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    say(f"mygpt web UI: {url}")
    say(f"data: {os.path.abspath(paths.DATA_DIR)} | checkpoints: {os.path.abspath(paths.CKPT_DIR)}")
    if host not in ("127.0.0.1", "localhost", "::1"):
        say("경고: 인증이 없는 서버입니다. 신뢰하는 네트워크에서만 사용하세요.")
    say("종료: Ctrl+C")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        say("서버를 종료합니다")
    finally:
        httpd.server_close()


__all__ = ["serve", "Handler", "list_data_files", "_resolve_data"]
