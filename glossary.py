"""
용어 사전 (관리 페이지 '용어 사전' 탭)
- 질문에 '질문에 나온 말'이 있으면 '같이 찾을 말'까지 넣어서 검색 (예: 로지스틱스 → GS1, 물류 바코드)
- 제품 구분: 라벨 저울 / 단순 저울 / 공통 → 질문한 제품에 맞는 용어만 적용
  (단순 저울 문의에 '라벨폼·로지스틱스' 같은 라벨 저울 용어가 붙지 않게)
- 직접 만든 용어: PRIVATE_DIR/glossary/terms.json (Railway Volume, 저장 즉시 적용)
- 노션 자동 용어: 노션 묶음의 한글·영문 이름 ↔ 번호. 빼거나 숨긴 것은 따로 기억 → 노션을 다시 올려도 안 생김
- 처음 한 번: 서버에 저장된 사전이 없으면 data/glossary.csv 를 가져옴 (그 뒤로 csv 는 안 씀 → 삭제해도 됨)
- 못 찾은 질문: PRIVATE_DIR/glossary/missed.json (최근 300개)
"""
import csv
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

BASE = Path(__file__).parent
SEED_CSV = BASE / "data" / "glossary.csv"
PRODUCTS = ("all", "Label Scale", "Simple Weight Scale")
_lock = threading.Lock()
_cache = {"mtime": None, "data": None, "auto_key": None, "auto": []}
_usage = {"dirty": False, "saved": 0.0}

LABEL_WORDS = re.compile(r"라벨|바코드|상품|PLU|정산|메뉴코드|필오프|PEEL|상점명|인쇄|로지스틱스|GS1|HRI", re.I)

# 처음 만들 때 같이 넣는 용어 (csv 에 없던 것)
DEFAULT_EXTRA = [
    {"term": "로지스틱스", "expand": ["GS1", "물류 바코드", "logistics"], "product": "Label Scale", "bidir": True},
    {"term": "HRI", "expand": ["바코드 아래 숫자", "사람이 읽는 문자"], "product": "Label Scale", "bidir": False},
    {"term": "괄호", "expand": ["bracket", "( )"], "product": "Label Scale", "bidir": True},
    {"term": "화폐 기호", "expand": ["화폐 단위", "통화 기호", "$", "달러 표시", "Price Output Format"], "product": "Label Scale", "bidir": True},
    {"term": "Z리포트", "expand": ["Z-Report", "Z report", "Z 정산", "Z1 Report", "Z2 Report"], "product": "Label Scale", "bidir": True},
    {"term": "X리포트", "expand": ["X-Report", "X report", "X 정산"], "product": "Label Scale", "bidir": True},
    {"term": "단가 변경", "expand": ["단가 입력", "Unit Price Change", "단가 수정"], "product": "Label Scale", "bidir": True},
    {"term": "물류 바코드", "expand": ["GS1", "로지스틱스", "logistics barcode"], "product": "Label Scale", "bidir": False},
]
SEED_VERSION = 3       # DEFAULT_EXTRA 에 새 기본 용어를 넣으면 올림 → 이미 만든 서버 사전에도 빠진 것만 한 번 추가


def _dir() -> Path | None:
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "glossary" if d else None


def norm(t: str) -> str:
    return re.sub(r"\s+", "", (t or "")).lower()


def _clean_list(xs):
    out = []
    for x in xs or []:
        x = re.sub(r"\s+", " ", str(x)).strip()
        if x and norm(x) not in {norm(y) for y in out}:
            out.append(x)
    return out


def _seed() -> dict:
    terms = []
    if SEED_CSV.exists():
        with open(SEED_CSV, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                t = (row.get("term") or "").strip()
                ex = (row.get("expand") or "").strip()
                if not t or not ex:
                    continue
                prod = "Label Scale" if LABEL_WORDS.search(t + " " + ex) else "all"
                same = next((x for x in terms if norm(x["term"]) == norm(t) and x["product"] == prod), None)
                if same:               # '라벨폼' / '라벨 폼' 처럼 띄어쓰기만 다른 줄은 하나로
                    same["expand"] = _clean_list(same["expand"] + [ex])
                else:
                    terms.append({"term": t, "expand": [ex], "product": prod, "bidir": False})
    have = {norm(t["term"]) for t in terms}
    terms += [dict(x) for x in DEFAULT_EXTRA if norm(x["term"]) not in have]
    for t in terms:
        t.update(id=uuid.uuid4().hex[:10], used=0, last_used="")
    return {"version": 1, "seed": SEED_VERSION, "terms": terms, "notion_off": {}, "notion_hidden_rows": []}


def _upgrade(data: dict) -> bool:
    """새 기본 용어를 기존 사전에 한 번만 추가 (관리자가 지운 용어를 다시 살리지 않도록 버전으로 1회만)"""
    if data.get("seed", 1) >= SEED_VERSION:
        return False
    have = {(norm(t["term"]), t.get("product")) for t in data.get("terms", [])}
    for x in DEFAULT_EXTRA:
        if (norm(x["term"]), x["product"]) not in have:
            data.setdefault("terms", []).append(dict(x, id=uuid.uuid4().hex[:10], used=0, last_used=""))
    data["seed"] = SEED_VERSION
    return True


def load() -> dict:
    """직접 만든 용어 + 노션에서 뺀 태그 기록"""
    d = _dir()
    f = d / "terms.json" if d else None
    with _lock:
        if f and f.exists():
            m = f.stat().st_mtime
            if _cache["mtime"] != m:
                _cache.update(mtime=m, data=json.loads(f.read_text(encoding="utf-8")))
                if _upgrade(_cache["data"]):
                    _write(_cache["data"])
            return _cache["data"]
        if _cache["data"] is None:
            _cache["data"] = _seed()
            if d:                      # 서버(Volume)가 있으면 처음 한 번 저장
                d.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(_cache["data"], ensure_ascii=False), encoding="utf-8")
                _cache["mtime"] = f.stat().st_mtime
        return _cache["data"]


def _write(data: dict):
    d = _dir()
    _cache["data"] = data
    if not d:
        return
    d.mkdir(parents=True, exist_ok=True)
    f = d / "terms.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)
    _cache["mtime"] = f.stat().st_mtime


def save(terms: list, notion_off: dict, notion_hidden_rows: list) -> dict:
    """관리 페이지에서 저장 (직접 만든 용어 전체 + 노션 자동 용어에서 뺀 것)"""
    old = {t["id"]: t for t in load().get("terms", [])}
    out, seen = [], set()
    for t in terms:
        term = re.sub(r"\s+", " ", str(t.get("term") or "")).strip()
        ex = _clean_list(t.get("expand"))
        if not term or not ex:
            continue
        if len(term) > 60 or len(ex) > 30:
            raise ValueError(f"너무 긴 용어입니다: {term[:20]}")
        prod = t.get("product") if t.get("product") in PRODUCTS else "all"
        key = (norm(term), prod)
        if key in seen:
            raise ValueError(f"같은 용어가 두 번 있어요: {term}")
        seen.add(key)
        tid = t.get("id") if t.get("id") in old else uuid.uuid4().hex[:10]
        prev = old.get(tid, {})
        out.append({"id": tid, "term": term, "expand": ex, "product": prod, "bidir": bool(t.get("bidir")),
                    "used": prev.get("used", 0), "last_used": prev.get("last_used", "")})
    off = {norm(k): _clean_list(v) for k, v in (notion_off or {}).items() if _clean_list(v)}
    hidden = sorted({norm(x) for x in notion_hidden_rows or [] if norm(x)})
    with _lock:
        _write({"version": 1, "seed": SEED_VERSION, "terms": out, "notion_off": off, "notion_hidden_rows": hidden})
    return {"ok": True, "count": len(out)}


# ── 노션 자동 용어 ──────────────────────────────
def notion_auto() -> list:
    """노션 항목 이름(한글·영문) → 같이 찾을 말(다른 이름, 번호). 노션이 바뀔 때만 다시 만듦"""
    import notion_kb
    entries, _ = notion_kb.load()
    key = (id(entries), len(entries))
    if _cache["auto_key"] == key:
        return _cache["auto"]
    rows = {}
    for e in entries:
        if notion_kb.unfinished(e):
            continue
        code = (e.get("code") or "").strip()
        names = _clean_list([re.sub(r"\s*[\(（][^)）]*[\)）]\s*|\s*[:：]?\s*\*.*$", "", e.get(k) or "").strip()
                             for k in ("title_ko", "title", "title_en")])
        names = [n for n in names if len(norm(n)) >= 3]
        for n in names:
            ex = _clean_list([x for x in names if norm(x) != norm(n)] + [code])
            if not ex:
                continue
            r = rows.setdefault(norm(n), {"term": n, "expand": [], "product": "Label Scale", "source": "notion"})
            r["expand"] = _clean_list(r["expand"] + ex)
    _cache.update(auto_key=key, auto=list(rows.values()))
    return _cache["auto"]


def all_terms() -> list:
    """직접 + 노션 자동(뺀 태그·숨긴 줄 반영). 직접 만든 용어와 겹치면 직접 만든 것 우선"""
    data = load()
    mine = [dict(t, source="me") for t in data.get("terms", [])]
    have = {norm(t["term"]) for t in mine}
    off = data.get("notion_off", {})
    hidden = set(data.get("notion_hidden_rows", []))
    auto = []
    for r in notion_auto():
        k = norm(r["term"])
        if k in have:
            continue
        gone = {norm(x) for x in off.get(k, [])}
        auto.append(dict(r, expand=[x for x in r["expand"] if norm(x) not in gone],
                         off=[x for x in r["expand"] if norm(x) in gone], hidden=k in hidden, bidir=False))
    return mine + auto


# ── 질문 넓히기 ─────────────────────────────────
def _product_ok(t_prod: str, product: str) -> bool:
    if not t_prod or t_prod == "all":
        return True
    if not product:                # 제품을 모르면 라벨 저울 기준 (노션·대부분 문서가 라벨 저울)
        return t_prod == "Label Scale"
    return t_prod.lower() == product.lower()


def matches(query: str, product: str = "") -> list:
    """[(질문에서 찾은 말, [더할 말…], 용어 id)]"""
    q = norm(query)
    if not q:
        return []
    out, done = [], set()
    for t in all_terms():
        if norm(t["term"]) in done:
            continue
        if t.get("hidden") or not _product_ok(t.get("product", "all"), product):
            continue
        if not t["expand"]:
            continue
        if norm(t["term"]) in q:
            out.append((t["term"], list(t["expand"]), t.get("id")))
            done.add(norm(t["term"]))
        elif t.get("bidir"):
            hit = next((x for x in t["expand"] if (len(norm(x)) >= 2 or not norm(x).isalnum()) and norm(x) in q), None)
            if hit:
                out.append((hit, [t["term"]] + [x for x in t["expand"] if x != hit], t.get("id")))
    return out


RELATED_RE = re.compile(r"^\s*관련\s*[:：]?\s*", re.I)
CODE_IN_TERM_RE = re.compile(r"(?:메뉴\s*코드|menu|메뉴|(?<![A-Za-z0-9])m)\s*[- ]?\s*(\d{4})(?!\d)"
                             r"|(?:파라미터|(?<![A-Za-z0-9])p)\s*[- ]?\s*(\d{3})(?!\d)|기능\s*키\s*(\d{1,3})(?!\d)", re.I)


def _codes(text: str) -> list:
    out = []
    for a, b, c in CODE_IN_TERM_RE.findall(text or ""):
        out.append("M" + a if a else "P" + b if b else "K" + c)
    return out


def expand(query: str, product: str = "", count: bool = True) -> str:
    """질문에 용어 사전의 '더할 말'을 붙임. '관련 1520'처럼 '관련'으로 시작하는 말은 검색어에 넣지 않음(관련 설정용)"""
    m = matches(query, product)
    if count and m:
        _touch({i for _, _, i in m if i})
    extra = [x for _, ex, _ in m for x in ex if not RELATED_RE.match(x) and norm(x) not in norm(query)]
    return (query + " " + " ".join(dict.fromkeys(extra))).strip()


def target_codes(query: str, product: str = "") -> list:
    """용어 사전이 가리키는 항목 번호 ('라벨 설정' → '메뉴코드 1510' → ['M1510']). 답변의 본 항목으로 씀"""
    out = []
    for _, ex, _ in matches(query, product):
        for x in ex:
            if not RELATED_RE.match(x):
                out += _codes(x)
    return list(dict.fromkeys(out))


def related_codes(query: str, product: str = "") -> list:
    """용어 사전의 '관련 1520', '관련 메뉴코드 1732' → ['M1520', 'M1732'] (답 아래 '관련 설정'에 먼저 보여줌)"""
    out = []
    for _, ex, _ in matches(query, product):
        for x in ex:
            if RELATED_RE.match(x):
                rest = RELATED_RE.sub("", x)
                out += _codes(rest) or (["M" + rest.strip()] if re.fullmatch(r"\d{4}", rest.strip()) else [])
    return list(dict.fromkeys(out))


def _touch(ids: set):
    """쓰인 횟수·최근 사용 (정렬용). 파일 저장은 1분에 한 번만"""
    data = load()
    now = time.strftime("%Y-%m-%d %H:%M")
    for t in data.get("terms", []):
        if t["id"] in ids:
            t["used"] = t.get("used", 0) + 1
            t["last_used"] = now
            _usage["dirty"] = True
    if _usage["dirty"] and time.time() - _usage["saved"] > 60:
        with _lock:
            try:
                _write(data)
            except Exception as e:
                print(f"⚠ 용어 사용 기록 저장 실패: {e}")
        _usage.update(dirty=False, saved=time.time())


# ── 못 찾은 질문 ────────────────────────────────
def log_missed(question: str, product: str = ""):
    d = _dir()
    q = re.sub(r"\s+", " ", (question or "")).strip()
    if not d or not q or len(q) > 300:
        return
    with _lock:
        d.mkdir(parents=True, exist_ok=True)
        f = d / "missed.json"
        items = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        hit = next((x for x in items if norm(x["q"]) == norm(q)), None)
        now = time.strftime("%Y-%m-%d %H:%M")
        if hit:
            hit.update(n=hit["n"] + 1, last=now, product=product or hit.get("product", ""))
        else:
            items.append({"q": q, "n": 1, "last": now, "product": product or ""})
        items = sorted(items, key=lambda x: x["last"], reverse=True)[:300]
        f.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


def missed() -> list:
    d = _dir()
    f = d / "missed.json" if d else None
    return json.loads(f.read_text(encoding="utf-8")) if f and f.exists() else []


def clear_missed(q: str):
    d = _dir()
    f = d / "missed.json" if d else None
    if not (f and f.exists()):
        return
    with _lock:
        items = [x for x in json.loads(f.read_text(encoding="utf-8")) if norm(x["q"]) != norm(q)]
        f.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
