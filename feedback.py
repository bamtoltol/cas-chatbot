"""
답변 피드백 ('도움이 됐나요? 예 / 아니요')
- PRIVATE_DIR/feedback/feedback.json 에 저장 (GitHub 에 올라가지 않음)
- 관리 페이지 '피드백' 탭에서 '아니요' 목록을 보고, 고친 뒤 '처리 완료'로 표시
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

_lock = threading.Lock()
MAX_ITEMS = 2000


def _file() -> Path | None:
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "feedback" / "feedback.json" if d else None


def _load() -> list:
    f = _file()
    return json.loads(f.read_text(encoding="utf-8")) if f and f.exists() else []


def _save(items: list):
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(items[-MAX_ITEMS:], ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def add(item: dict) -> str:
    if not _file():
        return ""
    fid = uuid.uuid4().hex[:12]
    rec = {"id": fid, "at": time.strftime("%Y-%m-%d %H:%M"), "done": False,
           "helpful": bool(item.get("helpful")),
           "question": (item.get("question") or "")[:500],
           "answer": (item.get("answer") or "")[:3000],
           "comment": (item.get("comment") or "")[:500],
           "product": item.get("product") or "", "model": item.get("model") or "",
           "country": item.get("country") or "", "role": item.get("role") or "",
           "sources": [str(s)[:80] for s in (item.get("sources") or [])][:6]}
    with _lock:
        items = _load()
        items.append(rec)
        _save(items)
    return fid


def comment(fid: str, text: str):
    with _lock:
        items = _load()
        for x in items:
            if x["id"] == fid:
                x["comment"] = (text or "")[:500]
        _save(items)


def listing() -> dict:
    items = _load()
    return {"items": list(reversed(items)),
            "counts": {"yes": sum(x["helpful"] for x in items), "no": sum(not x["helpful"] for x in items),
                       "open": sum(not x["helpful"] and not x["done"] for x in items)}}


def set_done(fid: str, done: bool = True):
    with _lock:
        items = _load()
        for x in items:
            if x["id"] == fid:
                x["done"] = done
        _save(items)
