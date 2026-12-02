"""
노션 '저울 기능 매뉴얼' (메뉴 · 파라미터 · 기능키 · 기능 디파인) → 챗봇 검색용 저장소
- 관리 페이지에서 '노션 묶음'(JSON) 을 올리면 PRIVATE_DIR/notion/ 에 저장 (GitHub 에 올라가지 않음)
  · full  : 전체를 새 묶음으로 교체
  · delta : 바뀐 항목만 추가·수정, removed 의 항목은 삭제
- 사진은 묶음 속 서명 주소(1시간 유효)에서 서버가 바로 내려받아 저장
- 항목 1개 = 검색 단위 1개 (표의 한 줄 + 하위 페이지 본문 + 사진)

묶음 형식 (Claude 가 노션에서 읽어 만듦)
{"version":1, "mode":"full"|"delta", "generated_at":"...", "product":"Label Scale",
 "entries":[{"id","kind":"menu|param|key|define","code":"M1233","title","title_en",
             "models":["공통"|"CL5200N/CL5500N"...], "regions":["공통"|"국내"|"해외"|...],
             "tags":[...], "define":"USE_TAX_RATE", "is_define":bool, "min_role":"user|rnd",
             "edited":"ISO", "text":"본문(사진 자리는 [[사진:n]])",
             "sections":{"사용 전 설정 사항":"...", "기능 사용 방법":"...", ...},
             "images":[{"n":1,"url":"https://...","caption":"...","context":"바로 앞 단계 문장"}],
             "prereq":["M1261", ...], "links":["M1232", ...]}],
 "removed":["notion page id", ...]}
"""
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

MANUAL_ID = "NOTION_FUNC"                  # 검색 결과·그림 주소에서 쓰는 문서 ID
MANUAL_NAME = "기능 매뉴얼(노션)"
OFFSET = 9_000_000                         # 다른 문서와 겹치지 않는 '문서 페이지' 번호 구간
SEM_MIN = float(os.getenv("NOTION_SEM_MIN", "0.72"))   # 노션 항목을 '관련 있음'으로 볼 의미 유사도 (실서버에서 조정)
KIND_LABEL = {"menu": "메뉴", "param": "파라미터", "key": "기능키", "define": "기능 디파인"}
# 화면 '출처'에 보이는 이름 ('노션'이라는 말은 쓰지 않음)
SOURCE_NAME = {"menu": "메뉴 매뉴얼", "param": "파라미터 매뉴얼", "key": "기능키 매뉴얼", "define": "디파인 매뉴얼"}


def source_name(e: dict) -> str:
    return SOURCE_NAME.get(e.get("kind"), "기능 매뉴얼")


def code_label(e: dict) -> str:
    """출처·목록 표기용 번호: M1872 / P535 / 22번"""
    c = (e.get("code") or "").upper()
    return (c[1:] + "번") if c.startswith("K") else c


def full_label(e: dict) -> str:
    """답변·안내용 이름표: 기능키 129번 / M1872 / P535 / (디파인은 번호 없음)"""
    c = (e.get("code") or "").upper()
    if c.startswith("K"):
        return f"기능키 {c[1:]}번"
    return c


def clean_title(t: str) -> str:
    """'메시지 표시시간(0.1s)' → '메시지표시시간' (괄호·공백 제거, 메세지/메시지 통일) — 정확한 이름 비교용"""
    t = re.sub(r"[\(\[（].*?[\)\]）]", "", t or "")
    return re.sub(r"\s+", "", t).lower().replace("메세지", "메시지")


def unfinished(e: dict) -> bool:
    """제목에 '작성'(작성 중 · 작성필요 · 작성해야함 · 미작성)이 붙은 항목은 싣지 않음"""
    return "작성" in (e.get("title") or "") + " " + (e.get("code_raw") or "")

STATUS = {"state": "없음"}
_lock = threading.Lock()
_cache = {"mtime": None, "entries": [], "vecs": None}


def _dir() -> Path | None:
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "notion" if d else None


def image_path(entry_id: str, n: int) -> Path:
    return _dir() / "img" / f"{re.sub(r'[^0-9a-f-]', '', entry_id)}_{int(n)}.png"


# ── 불러오기 ─────────────────────────────────────
def load():
    """(entries, vecs). 항목 순서 = 검색 '페이지' 번호(1부터)"""
    d = _dir()
    f = d / "entries.json" if d else None
    if not (f and f.exists()):
        return [], None
    mtime = f.stat().st_mtime
    if _cache["mtime"] != mtime:
        entries = json.loads(f.read_text(encoding="utf-8"))
        npy = d / "vectors.npy"
        vecs = np.load(npy) if npy.exists() else None
        if vecs is not None and len(vecs) != len(entries):
            vecs = None
        if vecs is not None:
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        _cache.update(mtime=mtime, entries=entries, vecs=vecs)
    return _cache["entries"], _cache["vecs"]


def summary() -> dict:
    entries, vecs = load()
    by = {}
    for e in entries:
        by[e["kind"]] = by.get(e["kind"], 0) + 1
    meta = {}
    f = _dir() / "meta.json" if _dir() else None
    if f and f.exists():
        meta = json.loads(f.read_text(encoding="utf-8"))
    return {"count": len(entries), "by_kind": {KIND_LABEL.get(k, k): n for k, n in by.items()},
            "images": sum(len(e.get("images", [])) for e in entries),
            "images_missing": sum(1 for e in entries for im in e.get("images", []) if not im.get("saved")),
            "searchable": vecs is not None, "last": meta, "status": STATUS, "embed": _embed_info(),
            "sync": _sync_info()}


def _sync_info() -> dict:
    try:
        import notion_sync
        return {"ready": bool(notion_sync.token()), **notion_sync.SYNC}
    except Exception as e:
        return {"ready": False, "state": f"오류: {e}"}


def _embed_info() -> dict:
    """질문 임베딩 상태 (관리자 화면에 실패 이유 표시용)"""
    try:
        import rag
        st = rag.EMBED_STATE
        return {"ok": not st["error"], "error": st["error"], "at": st["at"], "model": rag.EMBED_MODEL}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


# ── 가져오기 ─────────────────────────────────────
def entry_text(e: dict) -> str:
    """검색·답변에 쓰는 글 (머리말 + 본문)"""
    lbl = full_label(e) or KIND_LABEL.get(e['kind'], e['kind'])
    head = [f"[{lbl if lbl.startswith('기능키') else (KIND_LABEL.get(e['kind'], e['kind']) + ' ' + lbl).strip()}] {e.get('title', '')}"
            + (f" ({e['title_en']})" if e.get("title_en") else "")
            + (f" / {e['title_ko']}" if e.get("title_ko") and e.get("title_ko") != e.get("title") else "")]
    if e.get("models"):
        head.append("적용 모델: " + ", ".join(e["models"]))
    if e.get("regions"):
        head.append("지역: " + ", ".join(e["regions"]))
    if e.get("tags"):
        head.append("태그: " + ", ".join(e["tags"]))
    if e.get("prereq"):
        head.append("먼저 필요한 설정: " + ", ".join(e["prereq"]))
    return "\n".join(head) + "\n" + (e.get("text") or "")


def _download(url: str, out: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cas-chatbot"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        if len(data) < 100:
            return False
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(data))
        img.thumbnail((1400, 1400))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.png")
        img.convert("RGB").save(tmp, "PNG")
        tmp.replace(out)
        return True
    except Exception as e:
        print(f"⚠ 노션 사진 내려받기 실패 {out.name}: {e}")
        return False


def validate(bundle: dict) -> list:
    if not isinstance(bundle, dict) or bundle.get("version") != 1 or bundle.get("mode") not in ("full", "delta"):
        raise ValueError("노션 묶음 파일 형식이 아닙니다 (version 1, mode full/delta).")
    entries = bundle.get("entries") or []
    for e in entries:
        if not e.get("id") or e.get("kind") not in KIND_LABEL or not (e.get("title") or e.get("code")):
            raise ValueError(f"항목 형식 오류: {str(e)[:80]}")
        if e.get("min_role") not in (None, "user", "partner", "rnd"):
            raise ValueError(f"min_role 값 오류: {e.get('id')}")
    return [e for e in entries if not unfinished(e)]


def import_bundle(bundle: dict):
    """백그라운드에서 실행: 합치기 → 사진 내려받기 → 임베딩"""
    with _lock:
        try:
            STATUS.update(state="합치는 중", started=time.strftime("%Y-%m-%d %H:%M"))
            new = validate(bundle)
            old, _ = load()
            old_by = {e["id"]: e for e in old}
            if bundle["mode"] == "full":
                merged = {e["id"]: e for e in new}
                removed = [i for i in old_by if i not in merged]
            else:
                merged = dict(old_by)
                removed = [i for i in bundle.get("removed", []) if i in merged]
                for i in removed:
                    merged.pop(i, None)
                for e in new:
                    merged[e["id"]] = e
            added = [e["id"] for e in new if e["id"] not in old_by]
            changed = [e["id"] for e in new if e["id"] in old_by and e.get("edited") != old_by[e["id"]].get("edited")]

            # 사진: 새로 받은 항목만 내려받기 (바뀌지 않은 항목은 예전 파일 유지)
            todo = [(e, im) for e in new for im in e.get("images", [])]
            for k, (e, im) in enumerate(todo, 1):
                STATUS["state"] = f"사진 내려받는 중 {k}/{len(todo)}"
                im["saved"] = bool(im.get("url")) and _download(im["url"], image_path(e["id"], im["n"]))
                im.pop("url", None)                      # 서명 주소는 저장하지 않음
            for i in removed:
                for p in (_dir() / "img").glob(f"{i}_*.png") if (_dir() / "img").exists() else []:
                    p.unlink(missing_ok=True)

            entries = sorted(merged.values(), key=lambda e: (e["kind"], e.get("code") or "", e["id"]))
            STATUS["state"] = f"검색용 변환 중 ({len(entries)}개)"
            from step2_build_index import embed_texts
            vecs = None
            try:
                vecs = embed_texts([entry_text(e) for e in entries], os.getenv("EMBED_MODEL", "gemini-embedding-2"))
            except BaseException as err:                 # 임베딩 실패해도 키워드 검색은 가능
                print(f"⚠ 노션 임베딩 실패 → 키워드 검색만: {err}")
                STATUS["embed_error"] = f"{os.getenv('EMBED_MODEL', 'gemini-embedding-2')}: {str(err)[:300]}"
            d = _dir()
            d.mkdir(parents=True, exist_ok=True)
            (d / "entries.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
            if vecs is not None:
                np.save(d / "vectors.npy", np.array(vecs, dtype=np.float32))
            elif (d / "vectors.npy").exists():
                (d / "vectors.npy").unlink()
            from admin import now_kst
            meta = {"at": now_kst(), "mode": bundle["mode"], "generated_at": bundle.get("generated_at", ""),
                    "added": len(added), "changed": len(changed), "removed": len(removed),
                    "images_failed": sum(1 for e, im in todo if not im.get("saved"))}
            (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            _cache["mtime"] = None
            STATUS.update(state=f"완료 ({meta['at']})", result=meta)
        except Exception as e:
            STATUS.update(state=f"실패: {e}")
            print(f"⚠ 노션 묶음 가져오기 실패: {e}")


# ── 고르기 (모델 · 지역 · 권한) ────────────────────
def _model_ok(e: dict, model: str) -> bool:
    ms = [m for m in e.get("models") or [] if m]
    if not model or not ms or "공통" in ms:
        return True
    key = model.strip().upper()
    return any(key == part.strip().upper() for m in ms for part in m.split("/"))


def _region_ok(e: dict, region_id: str, country: str) -> bool:
    rs = [r for r in (e.get("regions") or []) if r != "디파인"]   # '디파인'은 지역이 아니라 표시 → 지역 판단에서 뺌
    if not (country or "").strip() or not rs or "공통" in rs:
        return True
    if "국내" in rs and region_id == "KR":
        return True
    if "해외" in rs and region_id != "KR":
        return True
    return False


def special_only(e: dict) -> bool:
    """특정 고객·전용 펌웨어에만 있는 항목 (예: 국내-선우프레시, 미국, GDPDU) → R&D 전용"""
    rs = [r for r in (e.get("regions") or []) if r not in ("디파인",)]
    return bool(rs) and not any(r in ("공통", "국내", "해외") for r in rs)


def role_ok(e: dict, role: str) -> bool:
    order = {"user": 0, "partner": 1, "rnd": 2}
    need = "rnd" if special_only(e) else (e.get("min_role") or "user")
    return order.get(role, 0) >= order.get(need, 0)


def applies(e: dict, product: str, model: str, country: str, region_id: str, bundle_product: str = "Label Scale") -> bool:
    if (product or "").strip() and bundle_product and product.strip().lower() != bundle_product.lower():
        import products as P
        if P.current_product(product).lower() != bundle_product.lower():
            return False
    return _model_ok(e, model) and _region_ok(e, region_id, country)


# ── 검색 ─────────────────────────────────────────
_CODE_RE = re.compile(r"(?:(?<![A-Za-z0-9])(?:m|menu|메뉴)\s*[- ]?\s*(\d{4})(?!\d))|(?:(?<![A-Za-z0-9])p\s*[- ]?\s*(\d{3})(?!\d))"
                      r"|(?:(\d{3})\s*번?\s*파라미터)|(?:파라미터\s*(\d{3})(?!\d))|(?:기능\s*키\s*(\d{1,3})(?!\d))|(?:key\s*code\s*(\d{1,3})(?!\d))", re.I)


def codes_in(question: str) -> set:
    out = set()
    for m in _CODE_RE.finditer(question or ""):
        if m.group(1):
            out.add("M" + m.group(1))
        elif m.group(2) or m.group(3) or m.group(4):
            out.add("P" + (m.group(2) or m.group(3) or m.group(4)))
        elif m.group(5) or m.group(6):
            out.add("K" + (m.group(5) or m.group(6)))
    return out


_idf_cache = {"key": None, "idf": {}, "feats": {}}
SURE = {}          # 항목 id → 마지막 검색에서 '확실히 관련 있음' 여부


def _features(text: str) -> set:
    t = (text or "").lower()
    f = set(re.findall(r"[a-z0-9/]{2,}", t))
    for w in re.findall(r"[가-힣]+", t):
        f.update(w[i:i + 2] for i in range(len(w) - 1))
    return f


def _weighted_kw(query: str, pool: list, entries: list, text_key: str = "") -> np.ndarray:
    """흔한 말(어떻게·하려면·설정)보다 드문 말(단가·숫자키·Z-Report)에 무게를 둔 키워드 점수 (순서 정하기용)"""
    if text_key:     # 이름만 비교: 무게(드문 정도)는 기능 매뉴얼 전체 본문 기준 그대로
        _weighted_kw(query, pool[:1], load()[0]) if pool else None
        idf = _idf_cache["idf"]
        top = float(np.log((len(load()[0]) + 1) / 0.5))
        q = _features(query)
        w = {f: idf.get(f, top) for f in q}
        tot = sum(w.values()) or 1.0
        return np.array([sum(v for f, v in w.items() if f in _features(e[text_key])) / tot for _, e in pool])
    key = (id(entries), len(entries))
    if _idf_cache["key"] != key:
        feats = {e["id"]: _features(entry_text(e)) for e in entries}
        df = {}
        for fs in feats.values():
            for f in fs:
                df[f] = df.get(f, 0) + 1
        n = max(1, len(entries))
        _idf_cache.update(key=key, feats=feats, idf={f: float(np.log((n + 1) / (c + 0.5))) for f, c in df.items()})
    idf, feats = _idf_cache["idf"], _idf_cache["feats"]
    q = _features(query)
    top = float(np.log((len(entries) + 1) / 0.5))
    w = {f: idf.get(f, top) for f in q}       # 흔한 말일수록 가볍게 (기능 매뉴얼에 없는 말은 가장 무겁게 → 못 맞추면 감점)
    tot = sum(w.values()) or 1.0
    return np.array([sum(v for f, v in w.items() if f in feats.get(e["id"], ())) / tot for _, e in pool])


def search(query: str, question: str, pool: list, top_k: int, keyword_score, embed_query, question_terms: str = ""):
    """pool: [(번호, 항목)] → [(번호, 항목, 점수)] 점수순
    question_terms: 질문 + 용어 사전으로 넓힌 말 (예: 'Z리포트' → 'Z-Report') → 관련 여부 판단에도 씀"""
    entries, vecs = load()
    if not pool:
        return []
    idx = [i for i, _ in pool]
    raw_kw = np.array([keyword_score(question, entry_text(e)) for _, e in pool])   # 원래 질문 기준 일치 비율(0~1+)
    if question_terms and question_terms != question:
        raw_kw = np.maximum(raw_kw, [keyword_score(question_terms, entry_text(e)) for _, e in pool])
    kw = _weighted_kw(query, pool, entries)
    if kw.max() > 0:
        kw = kw / kw.max()
    score = kw
    raw_sem = np.zeros(len(pool))
    if vecs is not None:
        try:
            raw_sem = vecs[idx] @ embed_query(query)
            sem = (raw_sem - raw_sem.min()) / (raw_sem.max() - raw_sem.min() + 1e-9) if len(raw_sem) > 1 else raw_sem
            score = 0.6 * sem + 0.4 * kw
        except Exception as e:
            print(f"⚠ 노션 임베딩 검색 실패 → 키워드만: {e}")
    # 항목 이름(한글·영문)에 질문의 드문 말이 들어 있으면 가산 (같은 점수일 때 '바코드 …' 항목이 '바코드' 질문에 먼저)
    tq = question_terms or question
    title_kw = _weighted_kw(tq, [(i, {"id": "t:" + e["id"], "_t": " ".join(e.get(k) or "" for k in ("title", "title_ko", "title_en", "code"))})
                                 for i, e in pool], [{"id": "t:" + e["id"], "_t": " ".join(e.get(k) or "" for k in ("title", "title_ko", "title_en", "code"))}
                                                     for _, e in pool], text_key="_t")
    score = score + 0.4 * title_kw
    if re.search(r"키|버튼|\bkey\b", question or "", re.I):     # '…하는 키' 질문 → 기능키 항목 가산
        score = score + np.array([0.3 if e.get("kind") == "key" else 0.0 for _, e in pool])
    codes = codes_in(question)
    q = clean_title(question)
    # 이름이 질문에 그대로 들어 있으면(괄호 속 단위 등은 빼고 비교) 가장 먼저
    named = []
    for j, (_, e) in enumerate(pool):
        names = {clean_title(e.get(k) or "") for k in ("title", "title_ko", "title_en")}
        named.append(any(len(t) >= 3 and t in q for t in names))
    # 같은 번호에 여러 항목(M1873 판매기능 13개 등)이 있으면, 이름까지 맞는 항목만 번호 가산점
    named_codes = {(e.get("code") or "").upper() for j, (_, e) in enumerate(pool) if named[j]}
    for j, (_, e) in enumerate(pool):
        code = (e.get("code") or "").upper()
        if code and code in codes:
            score[j] += 2.0 if (named[j] or code not in named_codes) else 0.3
        if named[j]:
            score[j] += 1.5
    order = np.argsort(-score)[:top_k]
    # 상대 점수(score)는 순서용. '정말 관련 있는지'는 절대값(relevant)으로 판단:
    #   번호를 콕 집었거나, 질문 단어의 40% 이상이 겹치거나, 의미 유사도가 높을 때
    out = []
    for j in order:
        code = (pool[j][1].get("code") or "").upper()
        relevant = (code in codes and (named[j] or code not in named_codes)) or named[j] \
            or raw_kw[j] >= 0.4 or raw_sem[j] >= SEM_MIN
        # 확신도: 번호·이름이 맞거나, 의미가 가깝거나, 드문 말까지 맞음 → 답변 자료 맨 앞에 둘 만한 항목
        SURE[pool[j][1]["id"]] = bool((code in codes and (named[j] or code not in named_codes)) or named[j]
                                      or raw_sem[j] >= SEM_MIN or raw_kw[j] >= 0.5)
        out.append((pool[j][0], pool[j][1], float(score[j]), bool(relevant)))
    return out


def by_code(code: str):
    code = (code or "").upper()
    return [(i, e) for i, e in enumerate(load()[0]) if (e.get("code") or "").upper() == code]


def section(e: dict, name: str) -> str:
    for k, v in (e.get("sections") or {}).items():
        if name in k:
            return v or ""
    return ""
