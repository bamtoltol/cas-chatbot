"""
노션 '저울 기능 매뉴얼 DB' → 챗봇 노션 저장소 (서버가 직접 가져오기)

- Railway 환경변수 NOTION_TOKEN (노션 내부 통합 시크릿, '콘텐츠 읽기'만) 이 있어야 동작
- 통합은 '저울 기능 매뉴얼 DB' 페이지에만 연결 → 그 아래 데이터베이스 4개만 읽을 수 있음
- 관리 페이지 '노션에서 가져오기'
  · 미리보기(dry_run): 노션을 읽어서 추가/수정/삭제될 항목만 보여 줌 (저장 안 함)
  · 반영: 바뀐 항목만 묶음(delta)으로 만들어 notion_kb.import_bundle 로 넘김 (사진도 이때 내려받음)
- 내부 정보는 싣지 않음: NOTE · 개발 문서 위치 · 개발 관련 문서 · 문서제목/위치 속성은 읽지 않고,
  본문에서도 SVN·내부 경로·IP 줄은 지움
- 사람이 다듬은 이름(title_ko 등)과 공개 범위(min_role)는 이미 있는 항목이면 그대로 유지
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

NOTION_VERSION = "2022-06-28"
API = "https://api.notion.com/v1"

# 데이터베이스 ID (노션 '저울 기능 매뉴얼 DB' 페이지 안의 표 4개) — 바뀌면 환경변수로 덮어씀
DBS = {
    "param": os.getenv("NOTION_DB_PARAM", "328ca4fd238880a78620d4299c111fde"),
    "menu": os.getenv("NOTION_DB_MENU", "329ca4fd238880cbb373d94cb9e1c239"),
    "define": os.getenv("NOTION_DB_DEFINE", "33dca4fd238880a1951bd31371e47830"),
    "key": os.getenv("NOTION_DB_KEY", "350ca4fd238880b8a5c8e69410f5b3ec"),
}
SYNC = {"state": "없음"}          # 관리 화면에 보이는 진행 상태·미리보기 결과
_lock = threading.Lock()


def token() -> str:
    return (os.getenv("NOTION_TOKEN") or "").strip()


# ── 노션 API ─────────────────────────────────────
_rate = {"next": 0.0}
_rate_lock = threading.Lock()


def _throttle():
    """노션 한도(평균 초당 3회) 안에서 요청 간격을 맞춤 — 여러 스레드가 같이 써도 0.35초 간격"""
    with _rate_lock:
        now = time.time()
        wait = _rate["next"] - now
        _rate["next"] = max(now, _rate["next"]) + 0.35
    if wait > 0:
        time.sleep(wait)

def _api(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(5):
        req = urllib.request.Request(API + path, data=data, method=method, headers={
            "Authorization": f"Bearer {token()}", "Notion-Version": NOTION_VERSION,
            "Content-Type": "application/json"})
        try:
            _throttle()
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode())
            return out
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if e.code == 429 or e.code >= 500:
                time.sleep(float(e.headers.get("Retry-After") or 2 * (attempt + 1)))
                continue
            if e.code in (401, 403):
                raise RuntimeError("노션 토큰이 틀렸거나 권한이 없습니다 (NOTION_TOKEN 확인)") from None
            if e.code == 404:
                raise RuntimeError("노션 표를 찾을 수 없습니다 — 통합이 '저울 기능 매뉴얼 DB' 페이지에 연결됐는지 확인") from None
            raise RuntimeError(f"노션 오류 {e.code}: {msg}") from None
        except urllib.error.URLError as e:
            time.sleep(2 * (attempt + 1))
            last = e
    raise RuntimeError(f"노션에 연결할 수 없습니다: {last if 'last' in dir() else '재시도 초과'}")


def query_db(db_id: str) -> list:
    rows, cursor = [], None
    while True:
        body = {"page_size": 100} | ({"start_cursor": cursor} if cursor else {})
        r = _api("POST", f"/databases/{db_id}/query", body)
        rows += r.get("results", [])
        if not r.get("has_more"):
            return rows
        cursor = r.get("next_cursor")


TITLE_HINT = {"param": "파라미터", "menu": "저울 메뉴", "define": "디파인", "key": "기능키"}


def visible_databases() -> list:
    """이 토큰으로 읽을 수 있는 데이터베이스 목록 [(id, 제목)] — 연결이 어디에 붙었는지 확인용"""
    out, cursor = [], None
    for _ in range(10):
        body = {"filter": {"property": "object", "value": "database"}, "page_size": 100} | ({"start_cursor": cursor} if cursor else {})
        r = _api("POST", "/search", body)
        out += [(d["id"].replace("-", ""), rich(d.get("title"))) for d in r.get("results", [])]
        if not r.get("has_more"):
            break
        cursor = r.get("next_cursor")
    return out


def resolve_dbs(visible: list) -> dict:
    """기본 ID가 안 보이면 제목으로 찾음 (표를 옮기거나 복제해도 동작)"""
    ids = {i for i, _ in visible}
    found = {}
    for kind, db in DBS.items():
        if db.replace("-", "") in ids:
            found[kind] = db
        else:
            hit = [i for i, t in visible if TITLE_HINT[kind] in t]
            if len(hit) == 1:
                found[kind] = hit[0]
    return found


def children(block_id: str) -> list:
    out, cursor = [], None
    while True:
        q = f"?page_size=100" + (f"&start_cursor={cursor}" if cursor else "")
        r = _api("GET", f"/blocks/{block_id}/children{q}")
        out += r.get("results", [])
        if not r.get("has_more"):
            return out
        cursor = r.get("next_cursor")


# ── 속성 읽기 ────────────────────────────────────
def rich(rt) -> str:
    return "".join(x.get("plain_text", "") for x in (rt or []))


def prop(page: dict, name: str):
    p = (page.get("properties") or {}).get(name)
    if not p:
        return None
    t = p.get("type")
    v = p.get(t)
    if t in ("title", "rich_text"):
        return rich(v).strip()
    if t == "select":
        return (v or {}).get("name")
    if t == "multi_select":
        return [o.get("name") for o in v or []]
    if t == "url":
        return v
    return None


# ── 본문 블록 → 글 ───────────────────────────────
def page_text(page_id: str) -> tuple[str, dict]:
    """페이지 본문을 convert 가 읽는 글로. 사진은 <image source="블록ID">설명</image> 자리표 + {블록ID: 서명주소}"""
    files = {}
    lines = []

    def walk(bid: str, indent: str = ""):
        num = 0
        for b in children(bid):
            t = b.get("type")
            v = b.get(t) or {}
            if t != "numbered_list_item":
                num = 0
            txt = rich(v.get("rich_text"))
            if t in ("heading_1", "heading_2", "heading_3"):
                lines.append(f"### {txt}")
            elif t == "paragraph":
                lines.append(indent + txt)
            elif t == "bulleted_list_item":
                lines.append(f"{indent}- {txt}")
            elif t == "numbered_list_item":
                num += 1
                lines.append(f"{indent}{num}. {txt}")
            elif t == "to_do":
                lines.append(f"{indent}- [{'x' if v.get('checked') else ' '}] {txt}")
            elif t in ("quote", "callout", "toggle"):
                if txt:
                    lines.append(indent + txt)
            elif t == "code":
                lines.append(txt)
            elif t == "image":
                url = (v.get("file") or {}).get("url") or (v.get("external") or {}).get("url") or ""
                ref = b["id"]
                files[ref] = url
                lines.append(f'<image source="{ref}">{rich(v.get("caption"))}</image>')
                continue
            elif t == "table":
                for row in children(b["id"]):
                    cells = [" ".join(rich(c).split()) for c in (row.get("table_row") or {}).get("cells", [])]
                    if any(cells):
                        lines.append(" | ".join(cells))
                continue
            elif t == "synced_block":
                src = ((v.get("synced_from") or {}) or {}).get("block_id")
                walk(src or b["id"], indent)
                continue
            elif t in ("child_page", "child_database", "link_to_page", "bookmark", "embed", "file", "pdf", "video",
                       "divider", "table_of_contents", "breadcrumb", "unsupported"):
                continue
            if b.get("has_children"):
                sub = indent + ("  " if t in ("bulleted_list_item", "numbered_list_item", "to_do") else "")
                walk(b["id"], sub)

    walk(page_id)
    return "\n".join(lines), files


# ── 글 → 항목 (예전 묶음 도구와 같은 규칙) ─────────
SECTION_RE = re.compile(r"^#{2,3}\s*(.+?)\s*$", re.M)
IMG_RE = re.compile(r'<image source="([^"]+)"\s*(?:/>|>(.*?)</image>)', re.S)
CODE_M = re.compile(r"(?<![A-Za-z0-9])M\s?(\d{4})(?!\d)")
CODE_P = re.compile(r"(?<![A-Za-z0-9])P\s?(\d{3})(?!\d)")
INTERNAL = re.compile(r"(svn|\\\\|[A-Z]:\\|10\.10\.|192\.168\.|webhard|개발 문서 위치|개발 관련 문서)", re.I)


def _clean(t: str) -> str:
    t = re.sub(r"[ \t]+\n", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def convert(md: str, files: dict, props: dict, kind: str, page_id: str, edited: str) -> dict:
    images = []

    def img(m):
        n = len(images) + 1
        before = md[:m.start()]
        ctx = [l.strip() for l in IMG_RE.sub("", before).split("\n") if l.strip()]
        images.append({"n": n, "ref": m.group(1), "url": files.get(m.group(1), ""), "caption": (m.group(2) or "").strip(),
                       "context": (ctx[-1] if ctx else "")[:160]})
        return f"\n[[사진:{n}]]\n"
    text = _clean(IMG_RE.sub(img, md))
    text = "\n".join(l for l in text.split("\n") if not INTERNAL.search(l))       # 내부 경로·주소 줄 제거
    sections = {}
    parts = SECTION_RE.split(text)
    for k in range(1, len(parts), 2):
        body = parts[k + 1].strip()
        body_wo = re.sub(r"\[\[사진:\d+\]\]", "", body)
        if body_wo.strip() and not re.fullmatch(r"\s*기능키 번호 \| 기능키[^\n]*\s*", body_wo):
            sections[parts[k].strip()] = body
    own = props.get("code", "")
    pre = sections.get("사용 전 설정 사항", "")
    prereq = sorted(({"M" + c for c in CODE_M.findall(pre)} | {"P" + c for c in CODE_P.findall(pre)}) - {own})
    linked = sorted(({"M" + c for c in CODE_M.findall(text)} | {"P" + c for c in CODE_P.findall(text)}) - {own} - set(prereq))
    # 비어 있는 제목(관련 기능 키 표 머리만 있음 · 빈 사용 전 설정 · 빈 참고 사항) 정리
    text = re.sub(r"### 관련 기능 키\s*\n기능키 번호 \| 기능키[^\n]*\s*(?=\n###|\Z)", "", text)
    text = re.sub(r"###\s*(사용 전 설정 사항|참고 사항|관련 기능 키)\s*(?=\n###|\Z)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    e = {"id": page_id, "kind": kind, "edited": edited, "text": text, "sections": sections,
         "images": images, "prereq": prereq, "links": linked}
    e.update(props)
    return e


# ── 표 한 줄(속성) → 항목 정보 · 실을지 판단 ───────
def _digits(s) -> str:
    m = re.search(r"\d+", s or "")
    return m.group(0) if m else ""


def row_props(kind: str, page: dict) -> tuple[dict | None, str]:
    """(속성, 건너뛴 이유). 내부용 속성(NOTE·개발 문서 위치 등)은 읽지 않음"""
    as_list = lambda v: (v if isinstance(v, list) else [v]) if v else []
    if kind == "menu":
        status = prop(page, "기능 확인 여부") or []
        if "확인 완료" not in status:
            return None, "기능 확인 여부가 '확인 완료'가 아님"
        code = _digits(prop(page, "Menu Code"))
        title = prop(page, "이름") or ""
        p = {"code": "M" + code if code else "", "title": title, "title_en": title,
             "regions": as_list(prop(page, "Country")), "models": as_list(prop(page, "Model")),
             "tags": as_list(prop(page, "Tag")), "define": prop(page, "Define") or ""}
    elif kind == "param":
        code = _digits(prop(page, "Parameter"))
        ko, en = prop(page, "KOR") or "", prop(page, "ENG") or ""
        p = {"code": "P" + code if code else "", "title": ko or en, "title_ko": ko, "title_en": en,
             "regions": as_list(prop(page, "Country")), "models": as_list(prop(page, "Model")),
             "tags": as_list(prop(page, "TAG")), "define": prop(page, "Define") or ""}
    elif kind == "key":
        status = prop(page, "상태") or []
        if "작성완료" not in status:
            return None, "상태가 '작성완료'가 아님"
        code = _digits(prop(page, "key code"))
        en = (prop(page, "Name") or "").strip("[] ").strip()
        p = {"code": "K" + code if code else "", "title": en, "title_en": en,
             "regions": as_list(prop(page, "Country")), "models": as_list(prop(page, "Model")),
             "tags": as_list(prop(page, "TAG")), "define": prop(page, "Function Define") or ""}
    else:  # define
        name = prop(page, "기능 디파인") or ""
        ko = prop(page, "기능 설명") or ""
        p = {"code": "", "title": ko or name, "title_ko": ko, "title_en": name.replace("USE_", "").replace("_", " ").title(),
             "regions": as_list(prop(page, "Country")), "models": as_list(prop(page, "Model")),
             "tags": as_list(prop(page, "TAG")), "define": name}
    if not (p["code"] or kind == "define"):
        return None, "번호(코드)가 비어 있음"
    if not p["title"]:
        return None, "이름이 비어 있음"
    if re.search(r"작성", p["title"]):
        return None, "작성 중 표시"
    if p["define"] and "디파인" not in p["regions"]:
        p["regions"] = p["regions"] + ["디파인"]
    p["is_define"] = kind == "define" or bool(p["define"]) or "디파인" in p["regions"]
    p["min_role"] = "rnd" if kind == "define" else "user"     # 기능 디파인 표는 R&D만 검색·답변에 사용
    return p, ""


KEEP_FIELDS = ("title_ko", "min_role")        # 사람이 다듬은 값 → 이미 있는 항목이면 유지


LAST_PREVIEW = {"at": 0.0, "bundle": None, "summary": None}
PREVIEW_TTL = 40 * 60          # 사진 주소가 1시간만 유효 → 미리보기 후 40분 안에 가져오기를 누르면 다시 읽지 않음


def build(dry_run: bool, force: bool) -> dict:
    """노션을 읽어 delta 묶음 + 미리보기 요약을 만든다"""
    import notion_kb
    old, _ = notion_kb.load()
    old_by = {e["id"]: e for e in old}
    seen, new, skipped = set(), [], []
    counts, unreadable = {}, []
    SYNC["state"] = "읽을 수 있는 표 확인 중"
    visible = visible_databases()
    SYNC["visible"] = [t or "(제목 없음)" for _, t in visible][:30]
    dbs = resolve_dbs(visible)
    for kind in DBS:
        SYNC["state"] = f"{notion_kb.KIND_LABEL[kind]} 표 읽는 중"
        try:
            if kind not in dbs:
                raise RuntimeError("노션 표를 찾을 수 없습니다")
            rows = query_db(dbs[kind])
        except RuntimeError as err:
            if "찾을 수 없습니다" not in str(err):
                raise
            unreadable.append(kind)                           # 이 표만 권한 없음 → 건너뛰고 기존 항목은 그대로 둠
            continue
        counts[kind] = len(rows)
        todo = []
        for k, page in enumerate(rows, 1):
            if page.get("archived") or page.get("in_trash"):
                continue
            props, why = row_props(kind, page)
            if not props:
                skipped.append({"kind": kind, "title": rich(next((v.get("title") for v in page["properties"].values()
                                                                   if v.get("type") == "title"), [])), "why": why})
                continue
            pid = page["id"]
            seen.add(pid)
            edited = page.get("last_edited_time", "")
            prev = old_by.get(pid)
            if (prev and not force and prev.get("edited") == edited and prev.get("kind") == kind
                    and prev.get("src") == "sync" and all(im.get("saved") for im in prev.get("images", []))):
                continue                                      # 안 바뀐 항목은 본문을 다시 읽지 않음 (묶음 파일로 올린 항목·사진 빠진 항목은 다시 읽음)
            todo.append((pid, props, edited, prev))
        # 본문은 3개씩 동시에 읽음 (요청 간격은 _throttle 이 맞춤)
        from concurrent.futures import ThreadPoolExecutor
        done = [0]

        def read(item):
            md, files = page_text(item[0])
            done[0] += 1
            SYNC["state"] = f"{notion_kb.KIND_LABEL[kind]} 본문 읽는 중 {done[0]}/{len(todo)}"
            return item, md, files
        with ThreadPoolExecutor(max_workers=3) as ex:
            results = list(ex.map(read, todo))
        for (pid, props, edited, prev), md, files in results:
            e = convert(md, files, props, kind, pid, edited)
            e["src"] = "sync"
            if not re.sub(r"\[\[사진:\d+\]\]|###[^\n]*", "", e["text"]).strip():
                skipped.append({"kind": kind, "title": props["title"], "why": "본문이 비어 있음"})
                seen.discard(pid)
                continue
            if prev:
                for f in KEEP_FIELDS:
                    if prev.get(f) and not (f == "min_role" and kind == "define"):
                        e[f] = prev[f]
                if kind in ("key", "define") and prev.get("title_ko"):
                    e["title"] = prev["title_ko"]              # 기능키·디파인은 다듬은 한글 이름을 대표 이름으로
            elif kind == "key":
                desc = (e["sections"].get("기능 설명") or "").strip().split("\n")[0].strip("-* ")
                if desc and len(desc) <= 30:
                    e["title_ko"] = e["title"] = desc
            new.append(e)
    if len(unreadable) == len(DBS):
        seen_t = ", ".join(SYNC["visible"]) or "없음"
        raise RuntimeError(f"노션 표를 하나도 찾을 수 없습니다 — 연결이 '저울 기능 매뉴얼 DB' 페이지에 추가됐는지 확인 (지금 읽을 수 있는 표: {seen_t})")
    removed = [i for i in old_by if i not in seen and old_by[i].get("kind") not in unreadable]
    added = [e for e in new if e["id"] not in old_by]
    changed = [e for e in new if e["id"] in old_by]
    lab = lambda e: f"{notion_kb.full_label(e) or notion_kb.KIND_LABEL[e['kind']]} {e.get('title', '')}".strip()
    summary = {"rows": counts, "unreadable": [notion_kb.KIND_LABEL[k] for k in unreadable], "added": [lab(e) for e in added], "changed": [lab(e) for e in changed],
               "removed": [lab(old_by[i]) for i in removed], "skipped": skipped[:200],
               "images": sum(len(e["images"]) for e in new), "dry_run": dry_run, "force": force,
               "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    bundle = {"version": 1, "mode": "delta", "generated_at": summary["at"] + " (노션 직접)",
              "product": "Label Scale", "source": "노션 저울 기능 매뉴얼 DB (서버 직접 가져오기)",
              "entries": new, "removed": removed}
    return {"summary": summary, "bundle": bundle}


def run(dry_run: bool = True, force: bool = False):
    """백그라운드 실행. 미리보기면 요약만, 반영이면 import_bundle 까지"""
    if not _lock.acquire(blocking=False):
        return
    try:
        SYNC.clear()
        SYNC.update(state="시작", started=time.strftime("%Y-%m-%d %H:%M:%S"))
        cached = LAST_PREVIEW["bundle"] is not None and time.time() - LAST_PREVIEW["at"] < PREVIEW_TTL
        if not dry_run and not force and cached:
            res = {"bundle": LAST_PREVIEW["bundle"], "summary": dict(LAST_PREVIEW["summary"], dry_run=False)}
            SYNC["note"] = "방금 미리보기한 내용을 그대로 반영 (노션을 다시 읽지 않음)"
        else:
            res = build(dry_run, force)
        LAST_PREVIEW.update(at=time.time() if dry_run else 0.0, bundle=res["bundle"] if dry_run else None,
                            summary=res["summary"] if dry_run else None)
        SYNC["result"] = res["summary"]
        if dry_run:
            SYNC["state"] = "미리보기 완료 (저장 안 함)"
            return
        import notion_kb
        if not res["bundle"]["entries"] and not res["bundle"]["removed"]:
            SYNC["state"] = "바뀐 항목 없음"
            return
        SYNC["state"] = "반영 중 (사진 내려받기 · 검색 변환)"
        notion_kb.import_bundle(res["bundle"])
        SYNC["state"] = f"반영 완료 — {notion_kb.STATUS.get('state', '')}"
    except Exception as e:
        SYNC["state"] = f"실패: {e}"
        print(f"⚠ 노션 직접 가져오기 실패: {e}")
    finally:
        _lock.release()


def start(dry_run: bool, force: bool) -> bool:
    if _lock.locked():
        return False
    threading.Thread(target=run, args=(dry_run, force), daemon=True).start()
    return True


def auto_loop():
    """NOTION_SYNC_HOURS 가 있으면 그 간격마다 바뀐 항목만 자동 반영 (없으면 꺼짐)"""
    hours = float(os.getenv("NOTION_SYNC_HOURS") or 0)
    if hours <= 0 or not token():
        return

    def loop():
        while True:
            time.sleep(hours * 3600)
            run(dry_run=False, force=False)
    threading.Thread(target=loop, daemon=True).start()
