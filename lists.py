"""
관리 페이지 '목록 설정' 탭: 문서 유형 · 지역 · 언어 목록
- 처음에는 아래 DEFAULT 를 사용, 관리 페이지에서 저장하면 PRIVATE_DIR/lists.json (Railway Volume)
- 이름은 바꿔도 id 는 그대로 → 이미 올린 문서(catalog 의 doc_type·region·language 칸)는 계속 연결됨
- 문서 유형의 mode: manual(단계 안내 + 화면 그림) / protocol(설정 방법 + Type + 시리얼 + 쪽 전체 그림)
- 지역: 포함 국가 목록. default=True 인 지역(해외)은 '어느 지역에도 없는 나머지 국가'
"""
import json
import os
import re
from pathlib import Path

MODES = ("manual", "protocol")
DEFAULT = {
    "doc_types": [
        {"id": "user", "name": "사용자 매뉴얼", "mode": "manual", "hidden": False},
        {"id": "service", "name": "서비스 매뉴얼", "mode": "manual", "hidden": False},
        {"id": "function", "name": "기능 매뉴얼", "mode": "manual", "hidden": False},
        {"id": "protocol", "name": "프로토콜 문서", "mode": "protocol", "hidden": False},
    ],
    "regions": [
        {"id": "KR", "name": "국내(KR)", "countries": ["South Korea"]},
        {"id": "UN", "name": "해외(UN)", "countries": [], "default": True},
    ],
    "languages": [
        {"id": "ko", "name": "한국어"},
        {"id": "en", "name": "영어"},
    ],
}
# 같은 나라를 다르게 쓴 이름 (Lovable 은 영어 국가명을 보냄)
COUNTRY_ALIASES = {"korea": "south korea", "kr": "south korea", "대한민국": "south korea", "한국": "south korea",
                   "republic of korea": "south korea"}

_cache = {"mtime": None, "data": None}


def _store() -> Path | None:
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "lists.json" if d else None


def load() -> dict:
    path = _store()
    if not (path and path.exists()):
        return json.loads(json.dumps(DEFAULT))
    mtime = path.stat().st_mtime
    if _cache["mtime"] != mtime:
        _cache["data"], _cache["mtime"] = json.loads(path.read_text(encoding="utf-8")), mtime
    return json.loads(json.dumps(_cache["data"]))


def doc_mode(type_id: str) -> str:
    """문서 유형 id → 답변 방식. 목록에서 지워진 id 는 일반 매뉴얼로"""
    for t in load()["doc_types"]:
        if t["id"] == (type_id or "user"):
            return t.get("mode", "manual")
    return "protocol" if type_id == "protocol" else "manual"


def protocol_type_id() -> str:
    """파일명으로 프로토콜 문서를 자동 선택할 때 쓸 유형 id (답변 방식이 protocol 인 첫 유형)"""
    return next((t["id"] for t in load()["doc_types"] if t.get("mode") == "protocol" and not t.get("hidden")), "user")


def _norm_country(c: str) -> str:
    c = (c or "").strip().lower()
    return COUNTRY_ALIASES.get(c, c)


def country_region(country: str) -> str:
    """국가 → 지역 id (어느 지역에도 없으면 기본 지역)"""
    regions = load()["regions"]
    c = _norm_country(country)
    for r in regions:
        if not r.get("default") and c in {_norm_country(x) for x in r.get("countries", [])}:
            return r["id"]
    return next((r["id"] for r in regions if r.get("default")), "UN")


def doc_in_region(doc_region: str, region_id: str) -> bool:
    """문서의 region 칸: ALL(또는 빈칸) = 모든 지역, 'KR;JP' 처럼 여러 지역 가능"""
    ids = [x.strip() for x in (doc_region or "").split(";") if x.strip()]
    return not ids or "ALL" in ids or region_id in ids


def _new_id(name: str, taken: set, prefix: str) -> str:
    m = re.search(r"\(([A-Za-z]{2,5})\)", name)            # '일본(JP)' → JP
    base = m.group(1).upper() if m else (re.sub(r"[^A-Za-z0-9]+", "", name)[:12] or prefix)
    cand, n = base, 2
    while cand in taken:
        cand, n = f"{base}{n}", n + 1
    return cand


def save(data: dict, used: dict) -> dict:
    """관리 페이지 저장. used = {"doc_types": {id: 문서 수}, "regions": {...}, "languages": {...}}
    - 새 항목(id 없음)은 id 자동 생성 (언어는 입력한 코드)
    - 문서가 있는 항목은 지울 수 없음, 기본 지역은 하나 필요"""
    out = {}
    for key in ("doc_types", "regions", "languages"):
        items, taken = [], set()
        for it in data.get(key, []):
            name = (it.get("name") or "").strip()
            if not name:
                raise ValueError("이름이 빈 항목이 있습니다.")
            iid = (it.get("id") or "").strip()
            if key == "languages":
                iid = iid.lower()
                if not re.fullmatch(r"[a-z]{2,8}(-[a-z0-9]{2,8})?", iid):
                    raise ValueError(f"언어 코드가 올바르지 않습니다: {name} ({iid or '빈칸'}) — 예: ja, zh-cn")
            elif not iid:
                iid = _new_id(name, taken | {"ALL"}, "T" if key == "doc_types" else "R")
            if iid in taken:
                raise ValueError(f"같은 코드가 두 번 있습니다: {iid}")
            taken.add(iid)
            row = {"id": iid, "name": name}
            if key == "doc_types":
                row["mode"] = it.get("mode") if it.get("mode") in MODES else "manual"
                row["hidden"] = bool(it.get("hidden"))
            if key == "regions":
                row["countries"] = [c.strip() for c in it.get("countries", []) if c.strip()]
                if it.get("default"):
                    row["default"], row["countries"] = True, []
            items.append(row)
        gone = [i for i, n in used.get(key, {}).items() if n and i not in taken]
        if gone:
            raise ValueError(f"문서가 있는 항목은 지울 수 없습니다: {', '.join(gone)}")
        out[key] = items
    if sum(1 for r in out["regions"] if r.get("default")) != 1:
        raise ValueError("'나머지 국가' 기본 지역이 하나 있어야 합니다.")
    dup = {}
    for r in out["regions"]:
        for c in r["countries"]:
            if _norm_country(c) in dup:
                raise ValueError(f"{c} 가 두 지역({dup[_norm_country(c)]}, {r['name']})에 들어 있습니다.")
            dup[_norm_country(c)] = r["name"]
    if not any(not t["hidden"] for t in out["doc_types"]):
        raise ValueError("선택지에 보이는 문서 유형이 하나는 있어야 합니다.")
    path = _store()
    if not path:
        raise ValueError("PRIVATE_DIR(Railway Volume)이 설정되지 않아 저장할 수 없습니다.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return out
