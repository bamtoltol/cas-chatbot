"""
CAS 기술지원 챗봇 - 핵심 로직 (RAG: 검색 + 답변 생성)

흐름 (수업 10주차: "조회·계산은 Python Tool, 판단·설명은 LLM")
  ① select_manual()  : 제품군·국가로 사용할 매뉴얼 결정        → Python 규칙
  ② search()         : 매뉴얼에서 질문과 관련된 페이지 검색     → Python (임베딩 + 키워드)
  ③ generate_answer(): 검색된 페이지만 근거로 답변 생성         → Gemini
  ④ answer()         : ①~③을 묶어서 최종 결과(답변/근거/이관여부) 반환
"""
import contextvars
import glossary
import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel

BASE = Path(__file__).parent
CATALOG = BASE / "data" / "manual_catalog.csv"
INDEX_DIR = BASE / "data" / "index"

load_dotenv(BASE / ".env")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
TOP_K = 5  # Gemini에게 넘겨줄 페이지 수

KOREA_NAMES = {"south korea", "korea", "kr", "대한민국", "한국", "republic of korea"}

from gemini_client import generate, get_client  # 재시도 + 대체 모델 기능 포함
from figures import load_figures                 # 매뉴얼 그림(화면/사진) 위치 정보
import storage
import notion_kb
from intent_model import classify                # 문의 분류 모델 (유형·긴급도, 서버에서 직접 실행)
from routing import ai_predict, route                        # AI 티켓 이관 판단 (이관 여부·담당 팀·우선순위)

FIG_MARK = re.compile(r"\{\{그림:(\d+-\d+)\}\}")  # 답변 속 그림 표시 형식: {{그림:30-5}}


# ─────────────────────────────────────────────
# ① 매뉴얼 선택 (Python 규칙)
# ─────────────────────────────────────────────
def country_to_region(country: str) -> str:
    """국가 → 지역 id (관리 페이지 '목록 설정'의 지역별 포함 국가 기준, 없으면 해외)"""
    import lists
    return lists.country_region(country)


def select_manual(product: str, country: str, model: str = ""):
    """제품군 + 모델 + 국가(국내 KOR / 해외 ENG)에 맞는 매뉴얼을 catalog에서 찾음. 없으면 None
    - catalog 의 models 칸: 그 매뉴얼이 적용되는 모델명 (세미콜론 ; 으로 구분)
    - models 칸이 비어 있으면 해당 제품군의 '공통 매뉴얼'로 취급
    """
    region = country_to_region(country)
    model_key = (model or "").strip().upper()
    common = None
    if True:
        for row in storage.catalog_rows():
            if row["product"].lower() != (product or "").lower() or not __import__("lists").doc_in_region(row["region"], region):
                continue
            models = [m.strip().upper() for m in row["models"].split(";") if m.strip()]
            if not models:
                common = common or row          # 제품군 공통 매뉴얼 (모델 지정 없음)
            elif model_key in models:
                return row                      # 모델 전용 매뉴얼 우선
    return common


# ── 권한: User < Partner < R&D. 문서마다 '최소 권한(min_role)'을 catalog에 적어 둠 ──
ROLE_LEVEL = {"user": 0, "partner": 1, "rnd": 2}
ROLE_LABEL = {"user": "User", "partner": "Partner", "rnd": "R&D"}
PAGE_OFFSET = 1000   # 문서별 페이지 번호 구간: catalog 1번째 문서 1~999, 2번째 1001~1999 ...


def normalize_role(role: str) -> str:
    r = (role or "").strip().lower().replace("&", "").replace(" ", "").replace("_", "")
    if r in ("rnd", "rd", "r&d", "연구소"):
        return "rnd"
    if r in ("partner", "dealer", "파트너"):
        return "partner"
    return "user"


def select_manuals(product: str, country: str, model: str = "", role: str = "user"):
    """권한으로 볼 수 있는 문서 중 제품군·모델·지역이 맞는 문서 목록 (catalog 순서 유지)
    - product 칸이 * 이면 모든 제품군, region 칸이 ALL 이면 모든 지역, models 칸이 비면 모든 모델"""
    import products as P                          # 이름이 바뀐 제품군·모델도 현재 이름으로 맞춰 비교
    import lists
    level = ROLE_LEVEL[normalize_role(role)]
    region = country_to_region(country)
    prod_now = P.current_product(product).lower()
    model_key = P.current_model(product, model).upper()
    out = []
    if True:
        for i, row in enumerate(storage.catalog_rows()):
            if ROLE_LEVEL.get(normalize_role(row.get("min_role") or "user"), 0) > level:
                continue
            # 제품군·모델·국가가 비어 있으면(모델 선택 없이 묻는 R&D) 그 조건은 따지지 않음
            if prod_now and row["product"] not in ("*", "") and P.current_product(row["product"]).lower() != prod_now:
                continue
            if (country or "").strip() and not lists.doc_in_region(row["region"], region):
                continue
            models = [P.current_model(row["product"], m).upper() for m in row["models"].split(";") if m.strip()]
            if model_key and models and model_key not in models:
                continue
            row = dict(row, _offset=i * PAGE_OFFSET)
            if (storage.index_dir(row["manual_id"]) / f"{row['manual_id']}.json").exists():
                out.append(row)
    return out


# ─────────────────────────────────────────────
# ② 매뉴얼 검색 (임베딩 유사도 + 키워드 일치)
# ─────────────────────────────────────────────
_index_cache = {}


def load_index(manual_id: str):
    if manual_id not in _index_cache:
        idx = storage.index_dir(manual_id)
        pages = json.loads((idx / f"{manual_id}.json").read_text(encoding="utf-8"))
        npy = idx / f"{manual_id}.npy"
        vecs = np.load(npy) if npy.exists() else None
        if vecs is not None and len(vecs) != len(pages):
            print(f"⚠ 임베딩 개수({len(vecs)})가 페이지 수({len(pages)})와 달라 키워드 검색만 사용합니다. "
                  f"step2_build_index.py 를 다시 실행하세요.")
            vecs = None
        if vecs is not None:
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        _index_cache[manual_id] = (pages, vecs)
    return _index_cache[manual_id]


def keyword_features(text: str):
    """키워드 비교용 특징: 영문/숫자 단어 + 한글은 2글자씩 쪼갠 조각
    (예: '영점이' → '영점','점이')  → 조사가 붙어도 매칭되도록"""
    text = text.lower()
    feats = set(re.findall(r"[a-z0-9/]{2,}", text))
    for word in re.findall(r"[가-힣]+", text):
        feats.update(word[i:i + 2] for i in range(len(word) - 1))
    return feats


def keyword_score(query: str, page_text: str) -> float:
    q = keyword_features(query)
    if not q:
        return 0.0
    page_norm = re.sub(r"\s+", " ", page_text.lower())
    score = sum(1 for f in q if f in page_norm) / len(q)
    # 에러 코드처럼 영문 대문자 구절이 그대로 있으면 가산점 (예: "ADM NOT IN CODE")
    for phrase in re.findall(r"[A-Za-z][A-Za-z /\-]{4,}[A-Za-z]", query):
        if phrase.lower().strip() in page_norm:
            score += 0.5
    return score


# ── 용어 사전: 현장 용어 → 매뉴얼 용어 (관리 페이지 '용어 사전' 탭, glossary.py) ──
_PRODUCT = contextvars.ContextVar("glossary_product", default="")


def expand_query(query: str, use_glossary: bool = True) -> str:
    """'라벨폼' 처럼 매뉴얼에 없는 표현을 매뉴얼 용어로 확장 + 'm1510' 같은 메뉴코드 정리
    (질문한 제품군에 맞는 용어만: 단순 저울 문의에는 라벨 저울 용어를 붙이지 않음)"""
    extra = []
    if use_glossary:
        query = glossary.expand(query, _PRODUCT.get(), count=False)
    for code in re.findall(r"(?:m|menu|메뉴)?\s*([1-9][0-9A-Z]{3})(?![0-9])", query, flags=re.I):
        extra.append(f"메뉴코드 {code.upper()}")
    return (query + " " + " ".join(extra)).strip()


# ── 목차(메뉴코드 ↔ 쪽) 색인: '4.7.1 라벨 포맷 (메뉴코드 1510)....76' ──
_toc_cache = {}


def toc_entries(manual_id: str):
    if manual_id not in _toc_cache:
        pages, _ = load_index(manual_id)
        printed_to_pdf = {p["printed_page"]: p["page"] for p in pages if p["printed_page"]}
        entries = []
        for p in pages:
            if not p["is_toc"]:
                continue
            for m in re.finditer(r"([^\n.]{2,40}?)\s*\(메뉴코드\s*([0-9A-Z]{4})\)\s*\.{2,}\s*(\d{1,3})", p["text"]):
                name = re.sub(r"^[\d.\s]+", "", m.group(1)).strip()
                pdf_page = printed_to_pdf.get(int(m.group(3)))
                if not pdf_page:
                    continue
                # 목차 쪽수가 1~2쪽 어긋난 경우가 있어, 주변 쪽 중 '메뉴코드 XXXX' 제목이 있는 쪽을 우선
                code_key = f"메뉴코드{m.group(2)}"
                near = [pdf_page + d for d in (0, -1, 1, -2, 2) if 1 <= pdf_page + d <= len(pages)]
                real = next((n for n in near if code_key in pages[n - 1]["text"].replace(" ", "")), pdf_page)
                entries.append({"name": name, "code": m.group(2), "page": real})
        _toc_cache[manual_id] = entries
    return _toc_cache[manual_id]


_toc_names_cache = {}


def toc_names(manual_id: str) -> dict:
    """목차의 메뉴코드 → 이름 (쪽 번호가 없는 '- 목록 (메뉴코드 1252)' 줄도 포함, 앞 항목 이름을 붙여 '원산지 목록')"""
    if manual_id not in _toc_names_cache:
        out, base = {}, ""
        try:
            pages, _ = load_index(manual_id)
        except Exception:
            pages = []
        for p in pages:
            if not p.get("is_toc"):
                continue
            for m in re.finditer(r"^\s*(?:[\d.]+\s*)?(-\s*)?([^\n(]{1,40}?)\s*\((?:메뉴코드|Menu\s*Code|MENU)\s*([0-9A-Z]{4})\)",
                                 p["text"], re.M | re.I):
                name = m.group(2).strip(" .-")
                if m.group(1) and name in ("목록", "삭제", "입력", "보기") and base:   # '- 목록' → '원산지 목록'
                    name = base + " " + name
                elif m.group(1):
                    pass
                else:
                    base = re.sub(r"\s*(입력|설정)$", "", name)
                out.setdefault(m.group(3), name)
        _toc_names_cache[manual_id] = out
    return _toc_names_cache[manual_id]


def toc_boost(manual_id: str, expanded: str):
    """질문(확장 후)에 목차 메뉴 이름이나 메뉴코드가 있으면 그 쪽에 가산점"""
    q = expanded.replace(" ", "").lower()
    boost = {}
    for e in toc_entries(manual_id):
        name = e["name"].replace(" ", "").lower()
        if (len(name) >= 2 and name in q) or f"메뉴코드{e['code'].lower()}" in q:
            boost[e["page"]] = boost.get(e["page"], 0) + 0.6
    return boost


# ── 질문 재작성: Gemini가 목차(메뉴 이름·코드)를 보고 사용자 표현을 매뉴얼 용어로 변환 ──
class Rewrite(BaseModel):
    keywords: str          # 매뉴얼에서 쓰는 용어로 바꾼 검색어
    menu_codes: list[str]  # 관련 있어 보이는 메뉴코드 (목차에 있는 것만)


def rewrite_query(question: str, manual_id: str, doc_titles: list = ()) -> str:
    """'아이피 설정', '라벨폼' 같은 현장 표현 → 매뉴얼 용어 + 메뉴코드. 실패하면 빈 문자열(검색은 원래 질문으로 계속)
    doc_titles: 함께 검색하는 다른 문서 제목 (예: USB Update Manual) → '다운'을 백업·복구로만 해석하지 않게"""
    from google.genai import types

    menus = "\n".join(f"- {e['code']} {e['name']}" for e in toc_entries(manual_id))
    others = "\n".join(f"- {t}" for t in doc_titles if t)
    prompt = f"""다음은 전자저울 사용자매뉴얼의 메뉴 목록(메뉴코드 이름)이다.
{menus}
{('함께 검색하는 다른 문서(제목):' + chr(10) + others + chr(10) + '질문이 이 문서 주제(예: 펌웨어 업데이트·다운로드)에 가까우면 그 문서의 말로 검색어를 만든다.') if others else ''}

사용자 질문: {question}

사용자는 매뉴얼과 다른 표현(줄임말, 구어체, 영어 발음 한글 표기 등)을 쓸 수 있다.
질문의 뜻을 매뉴얼에서 쓰는 용어로 바꾼 검색어(keywords)와, 위 목록 중 관련 있어 보이는 메뉴코드(menu_codes, 최대 3개)를 골라라.
관련 메뉴가 없으면 menu_codes 는 빈 배열로 둔다. 목록에 없는 코드는 만들지 않는다."""
    try:
        res, _ = generate(prompt, types.GenerateContentConfig(
            temperature=0, response_mime_type="application/json", response_schema=Rewrite),
            verbose=False, budget=20, models=[os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")])
        r = res.parsed or Rewrite(**json.loads(res.text))
        valid = {e["code"] for e in toc_entries(manual_id)}
        codes = [c for c in r.menu_codes if c in valid][:3]
        return (r.keywords + " " + " ".join(f"메뉴코드 {c}" for c in codes)).strip()
    except Exception as e:
        print(f"  ⚠ 질문 재작성 생략: {e}")
        return ""


_TR_CACHE: dict = {}
_HANGUL_RE = re.compile(r"[가-힣]")
_HANGUL = type("H", (), {"search": staticmethod(lambda t: _HANGUL_RE.search(re.sub(r"\{\{그림:[^}]*\}\}", "", t or "")))})


def translate_to_english(texts: list) -> dict:
    """노션 원문(한국어) 조각 → 영어. 영어 질문일 때 서버가 그대로 붙이는 글(설정 값 표, 먼저 필요한 설정, 화면 예시 설명)에 씀
    사진은 그대로 두고 글만 바꿈. {{그림:…}}·메뉴/파라미터 번호·[Y]/[N] 같은 값은 그대로. 실패하면 빈 dict(한국어 유지)"""
    from google.genai import types
    todo = [t for t in dict.fromkeys(texts) if t and _HANGUL.search(t) and t not in _TR_CACHE]
    if todo:
        prompt = ("Translate each Korean text in the JSON array into natural, concise English for an electronic scale "
                  "technical support answer. Keep exactly as-is: {{그림:...}} markers, menu/parameter/key codes "
                  "(e.g. M1914, P679, MENU 1510), values in brackets like [Y] [N] [3], numbers, line breaks and '|' table "
                  "separators. Use common CAS scale English terms (PLU, Label Format, Remote IP, Tare, Prepack). "
                  "Return a JSON array of strings in the same order and the same length.\n\n"
                  + json.dumps(todo, ensure_ascii=False))
        try:
            res, _ = generate(prompt, types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
                              verbose=False, budget=25, models=[os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")])
            out = json.loads(res.text)
            if isinstance(out, list) and len(out) == len(todo):
                for k, v in zip(todo, out):
                    if isinstance(v, str) and v.strip() and v.count("{{그림:") == k.count("{{그림:"):
                        _TR_CACHE[k] = v
        except Exception as e:
            print(f"  ⚠ 영어 번역 생략: {e}")
    return {t: _TR_CACHE[t] for t in texts if t in _TR_CACHE}


def english_notion_parts(answer_text: str, vt, prerequisites: list):
    """영어 질문: 답변 안 한국어 줄(화면 예시 설명 등), 설정 값 표, 먼저 필요한 설정 칸을 한 번에 영어로"""
    lines = [l for l in answer_text.split("\n") if _HANGUL.search(l)]
    vt_cells = []
    if vt:
        vt_cells = [vt.get("title", "")] + list(vt.get("header", [])) + [c for r in vt.get("rows", []) for c in r] + list(vt.get("notes", []))
    pre = [x for p in prerequisites for x in (p.get("title", ""), p.get("body", ""))]
    tr = translate_to_english(lines + vt_cells + pre)
    if not tr:
        return answer_text, vt, prerequisites
    f = lambda t: tr.get(t, t)
    answer_text = "\n".join(f(l) for l in answer_text.split("\n"))
    if vt:
        vt = {**vt, "title": f(vt.get("title", "")), "header": [f(c) for c in vt.get("header", [])],
              "rows": [[f(c) for c in r] for r in vt.get("rows", [])], "notes": [f(n) for n in vt.get("notes", [])]}
    prerequisites = [{**p, "title": f(p.get("title", "")), "body": f(p.get("body", ""))} for p in prerequisites]
    return answer_text, vt, prerequisites


_embed_cache = {}


EMBED_STATE = {"down_until": 0.0, "error": "", "at": ""}   # 임베딩 API가 계속 실패하면 잠시 건너뜀
EMBED_COOLDOWN = 300


def embed_query(query: str):
    """같은 질문은 한 번만 임베딩 (문서 여러 개를 검색해도 API 호출 1번 → 분당 호출 한도 절약)
    API가 실패하면 5분간 바로 예외를 내서 키워드 검색으로 넘어감 (질문마다 재시도하며 기다리지 않게)"""
    if query not in _embed_cache:
        if time.time() < EMBED_STATE["down_until"]:
            raise RuntimeError(f"임베딩 일시 중지 중: {EMBED_STATE['error']}")
        for attempt in range(2):
            try:
                res = get_client().models.embed_content(model=EMBED_MODEL, contents=[query])
                break
            except Exception as e:
                code = getattr(e, "code", None)
                if attempt == 1 or code in (400, 401, 403, 404):
                    EMBED_STATE.update(down_until=time.time() + EMBED_COOLDOWN,
                                       error=f"{EMBED_MODEL}: {str(e)[:300]}", at=time.strftime("%Y-%m-%d %H:%M:%S"))
                    print(f"⚠ 임베딩 실패 → {EMBED_COOLDOWN // 60}분간 키워드 검색만: {e}")
                    raise
                print(f"⚠ 임베딩 실패 → 1초 후 재시도: {e}")
                time.sleep(1)
        EMBED_STATE.update(down_until=0.0, error="")
        v = np.array(res.embeddings[0].values, dtype=np.float32)
        if len(_embed_cache) > 200:
            _embed_cache.clear()
        _embed_cache[query] = v / (np.linalg.norm(v) + 1e-9)
    return _embed_cache[query]


def search(manual_id: str, query: str, top_k: int = TOP_K,
           use_embedding: bool = True, use_toc: bool = True, use_glossary: bool = True):
    """질문과 관련성이 높은 페이지 top_k개 반환 (use_* 옵션은 성능 비교 실험용)"""
    pages, vecs = load_index(manual_id)
    query = expand_query(query, use_glossary)
    if not use_embedding:
        vecs = None

    kw = np.array([keyword_score(query, p["text"]) for p in pages])
    if kw.max() > 0:
        kw = kw / kw.max()

    if vecs is not None:
        try:
            sem = vecs @ embed_query(query)
            sem = (sem - sem.min()) / (sem.max() - sem.min() + 1e-9)
            score = 0.6 * sem + 0.4 * kw
        except Exception as e:
            print(f"⚠ 임베딩 검색 실패 → 키워드 검색만 사용: {e}")
            score = kw
    else:
        score = kw

    # 목차에서 메뉴 이름/코드가 맞는 쪽에 가산점
    for page_no, b in (toc_boost(manual_id, query).items() if use_toc else []):
        score[page_no - 1] += b

    # 목차 페이지, 빈 페이지는 제외
    for i, p in enumerate(pages):
        if p["is_toc"] or len(p["text"]) < 30:
            score[i] = -1

    order = np.argsort(-score)[:top_k]
    return [dict(pages[i], score=round(float(score[i]), 3)) for i in order]


# ─────────────────────────────────────────────
# ③ Gemini 답변 생성
# ─────────────────────────────────────────────
class GeminiAnswer(BaseModel):
    summary: str           # 맨 위 '결론' 한 문장 (예: "가능합니다. P637 값을 1~8 중 하나로 바꾸면 됩니다.")
    answer: str            # 사용자에게 보여줄 답변 (마크다운)
    found: bool            # 매뉴얼에서 해결 방법을 찾았는지
    escalate: bool         # 기술문의(연구소/AS) 접수가 필요한지
    escalate_reason: str   # 접수가 필요한 이유 (없으면 빈 문자열)
    used_pages: list[int]  # 답변 근거로 사용한 발췌의 '문서 페이지' 번호


DEFINE_NOTICE = ("※ 해당 기능은 일부 펌웨어에 추가 기능으로 적용되어 있어, "
                 "사용 중인 펌웨어에 이 기능이 적용되어 있는지 확인이 필요합니다. 기술문의로 확인을 요청드렸습니다.")
DEFINE_NOTICE_EN = ("※ This feature is available only as an add-on in some firmware versions. "
                    "We need to confirm whether it is included in your firmware, so a technical inquiry has been raised.")
DEFINE_REASON = "펌웨어 추가 기능(디파인) 적용 여부 확인 필요"
DEFINE_NAME = re.compile(r"\bUSE_[A-Z0-9_]+\b(\s*디파인(\s*전용)?)?")
DEFINE_MSG = ("이 기능은 특정 펌웨어(디파인)에서만 동작하는 기능이라 R&D 확인이 필요합니다.\n"
              "기술문의를 접수해 주시면 담당 부서에서 확인 후 안내드리겠습니다.")
RESTRICTED_MSG = ("문의하신 내용은 상위 권한 전용 문서에 있어 현재 계정으로는 안내가 어렵습니다.\n"
                  "기술문의를 접수해 주시면 담당 부서에서 확인 후 안내드리겠습니다.")

SYSTEM_PROMPT = """너는 CAS 상업용 전자저울 기술지원 챗봇이다.
규칙:
1. 반드시 [문서 발췌] 안의 내용만 근거로 답한다. 발췌에 없는 메뉴코드, 수치, 절차를 지어내지 않는다.
2. 답변은 [답변 언어]로 쓴다(한국어 질문 → 한국어, 영어 질문 → 영어, 번호만 쓴 질문 → 한국어). 문서가 다른 언어여도 그 언어로 옮겨 설명한다.
   사용자가 바로 따라 할 수 있게 번호 단계로 짧게 쓴다. 메뉴코드(예: MENU 1732)는 그대로 표기한다.
   - 첫 줄은 한 문장 요약, 그다음 "1. ", "2. " 단계는 반드시 각각 새 줄(\n)에서 시작한다.
   - 그림 표시 {{그림:ID}} 는 문장 안에 넣지 말고 반드시 단독 한 줄로 쓴다.
3. 발췌에서 해결 방법을 찾지 못하면 found=false, escalate=true 로 하고 "매뉴얼에서 확인되지 않아 기술문의 접수가 필요합니다"라고 안내한다.
4. 문서가 'A/S 센터로 문의' 또는 수리가 필요하다고 안내하는 경우, 그 의미를 설명하고 escalate=true 로 한다.
5. used_pages 에는 실제로 근거로 쓴 발췌 머리의 '문서 페이지' 번호만 넣는다.
6. 저울의 키(버튼)는 매뉴얼 표기처럼 대괄호로 표시한다. 예: '저장키를 누른다' → [저장] 키, '이송키' → [이송] 키, [취소], [실행], [발행], [영점], [용기]
7. 메뉴 진입 경로는 'MENU 1732 (라벨/티켓 크기)'처럼 메뉴코드와 이름을 함께 쓴다.
8. 각 발췌 아래 [그림 목록]이 있다. 답변의 각 단계마다, 그 단계와 '주변 설명'이 맞는 그림이 있으면
   그 단계 문장 바로 다음 줄에 {{그림:ID}} 형식으로 넣는다. (예: {{그림:30-5}}) 목록에 있는 ID만, 같은 그림은 한 번만 쓴다.
9. 문의자 권한에 맞춰 답한다.
@USER_RULE@   - Partner / R&D: 트러블슈팅 가이드 발췌가 있으면 그 점검 순서를 우선 안내한다.
10. [첨부 사진 분석]이 있으면 첫 줄에서 "올려주신 사진은 ○○로 보입니다"처럼 언급한다. '화면 문구(매뉴얼 표기로 보정)'가 있으면
    읽은 글자 대신 그 문구로 말하고 그 문구를 근거로 답한다. '같은 장면' 페이지가 있으면 그 페이지 내용을 우선 사용한다.
    - 질문 글이 있으면 질문 기준으로 답한다. 사진 내용이 질문과 관계없어 보이면 첫 줄에
      "올려주신 사진은 ○○로 보이는데, 질문하신 내용과 달라 질문 기준으로 답했습니다. 사진 내용은 따로 질문해 주세요."라고 쓴다.
    - 질문 글이 "첨부한 사진의 문제를 확인해 주세요"뿐이면 사진 기준으로 답한다.
    - '사진 속 화면의 모델'이 문의 제품 정보의 모델과 다르면 그 사실을 한 줄로 알린다 (예: 사진은 CL5500N-D, 선택한 모델은 CL3000).
11. 발췌 머리에 [프로토콜 문서]가 있으면 아래 순서의 소제목으로 답한다. 발췌에 있는 값만 쓰고, 없는 항목은 "문서에 없음"으로 적는다.
    **① 저울 설정 방법**: [저울 설정 방법] 쪽의 키 조작 순서를 질문한 Type 번호로 바꿔 단계별로 쓴다
      (USB 포트는 "typ xx", RS232 포트는 "r Ecr" 처럼 포트별 표시가 다르면 둘 다 안내).
    **② ECR Type**: 타입 번호와 쪽 제목(예: Type#6(Default)). 같은 번호의 쪽이 여럿이면 각각의 용도를 한 줄씩.
    **③ 시리얼 설정(RS-232c)**: [시리얼 설정] 줄의 Data bit / Parity / Stop bit / Baudrate 를 그대로.
    **④ 데이터 형식**: 요청·응답 순서(ENQ, ACK 등)와 데이터 구성(Prefix, Weight, Subfix, BCC 등)을 짧게.
    마지막 줄에 근거 쪽의 그림(쪽 전체 도식) {{그림:ID}} 를 단독 줄로 넣는다.
12. [그림 목록]에 "쪽 전체 그림(슬라이드)"이 있는 발췌로 답할 때는, 근거로 쓴 슬라이드 내용을 정리한 뒤 그 슬라이드 그림 {{그림:ID}} 를 단독 줄로 넣는다.
13. [권한 제한 문서]가 '있음'이고 [문서 발췌]만으로 질문에 답할 수 없으면, 추측하거나 일반 지식으로 답하지 말고
    "@RESTRICTED@" 라고 안내한 뒤 found=false, escalate=true, escalate_reason="상위 권한 전용 문서에만 있는 내용" 으로 한다.
    권한 제한 문서의 내용·제목은 언급하지 않는다. 발췌로 답할 수 있으면 이 규칙은 무시한다.
14. [기능 매뉴얼(노션)] 발췌로 답할 때는 아래 소제목을 쓴다.
    질문한 바로 그 메뉴(같은 메뉴코드)의 사용자 매뉴얼 발췌가 있을 때만 **① 메뉴 설명**(사용자 매뉴얼 내용)을 먼저 쓴다.
    파라미터(P…)·기능키 질문이거나, 사용자 매뉴얼 발췌가 다른 메뉴(먼저 필요한 설정 메뉴 등) 내용이면 ①을 쓰지 않는다.
    그다음 **② 실제 설정·테스트 방법**(노션의 사용 전 설정·기능 사용 방법을 번호 단계로, 단계마다 맞는 {{그림:ID}}),
    노션에 참고 사항이 있으면 **③ 참고 사항**. 사용자 매뉴얼 발췌가 없으면 ②, ③만 쓴다.
    발췌 머리말의 '먼저 필요한 설정'은 화면에 따로 접힘 칸으로 보여지므로 답변에는 쓰지 않는다
    (그 설정의 절차도, "먼저 ○○ 설정이 필요합니다" 같은 문장도 쓰지 않는다 — 서버가 따로 붙임).
    질문한 항목만 설명하고, 다른 메뉴·파라미터 발췌는 질문과 직접 관련 있을 때만 쓴다.
    답변에 '노션'이라는 말은 쓰지 않는다.
15. 발췌에 "[펌웨어 추가 기능]" 줄이 있으면 그 기능도 다른 항목처럼 내용을 그대로 안내한다.
    펌웨어 확인 안내 문장은 서버가 따로 붙이므로 쓰지 않는다. 디파인 이름(USE_로 시작하는 값)은 쓰지 않는다.
16. 발췌에 "[디파인 기능]" 줄이 있고 문의자 권한이 R&D 이면, 답변 첫 줄에 그 줄의 문장
    ("이 기능은 특정 디파인(…)을 사용하는 기능입니다.")을 그대로 쓴다. R&D 가 아니면 디파인 이름·define 값은 절대 쓰지 않는다.
17. 제품명·브랜드는 [문의 제품 정보]의 모델명만 쓴다. 발췌에 없는 다른 제품명·회사명을 지어내지 않는다.
18. 문의자는 라벨·바코드·티켓에 대해 '표시', '출력', '인쇄', '찍힘', '나오게'를 같은 뜻으로 쓴다.
    [용어 풀이]에 적힌 말도 같은 뜻이다 (예: GS1 = 로지스틱스 바코드). 낱말이 달라도 발췌의 기능이 질문한 기능과 같으면 그 발췌로 답한다.
19. 기능 매뉴얼 발췌에 '기능 사용 방법'이 없고 '기능 설명'(설정 값 표)만 있어도, 질문한 기능이면 found=true 로 답한다.
    그 항목(예: P596, MENU 1873)에서 원하는 설정 값(Y/N, 숫자)을 고르면 된다고 설정 값 표를 그대로 안내한다.
20. [설정 값 표]가 '화면에 표로 따로 보여짐'이면 값 목록을 답변에 다시 쓰지 않고, 질문 목적에 맞는 값만 짚어 준다
    (예: "원 표시는 1·2·5·6번 중에서 고르면 됩니다"). '없음'인데 발췌에 '설정 값 | 내용' 표가 있으면 "0~8번 중 선택"처럼 줄이지 말고
    값마다 뜻을 한 줄씩 빠짐없이 쓴다. 표 아래·기능 설명의 조건(예: "type 3, 4, 7, 8 은 P633 에 화폐 단위 등록 필요",
    "디스플레이·티켓은 P636")은 어느 경우든 함께 쓴다.
    [답변 언어]가 한국어이면 설정 값 예시의 화폐 기호 $ 는 한글 '원'으로 바꿔 쓴다 (예: "1 → 원 100.00", "2 → 100.00 원").
    한국어가 아니면 $ 그대로 쓴다.
21. summary 에는 맨 위 '결론' 한 문장을 쓴다 ([답변 언어]로, 70자 이내). 질문에 바로 답하는 말로 시작한다
    (예: "가능합니다. P637 값을 1~8 중 하나로 바꾸면 라벨 가격에 화폐 기호가 찍힙니다." / "M1732에서 라벨 폭·길이를 입력하면 됩니다.").
    found=false 이면 "매뉴얼에서 찾지 못해 기술문의로 확인이 필요합니다." 처럼 쓴다. answer 본문에는 이 결론 문장을 다시 쓰지 않는다.
22. 참고 사항(③)의 줄은 "주의: …" 또는 "참고: …"로 시작한다 (영어 답변이면 "Caution: …" / "Note: …"). 잘못 설정하면 문제가 생기는 내용(깨짐·잘림·덮어씀·삭제·초기화·재시작·안 됨·
    오류·"○○해야 한다"처럼 안 하면 출력이 잘리거나 안 나오는 조건, 예: "Total Price 칸을 늘려야 한다")은 "주의:", 알아 두면 좋은 정보(다른 설정과의 관계·동작 방식)는 "참고:". 한 줄에 하나씩, 줄 앞에 "-"·번호를 붙이지 않는다. 노션 참고 사항에 없는 내용은 지어내지 않는다.
23. 번호 확인 질문("용도 기능키가 207이야?", "라벨 크기가 1732번 맞아?")은 발췌에 그 이름과 그 번호가 **같은 항목**으로
    적혀 있을 때만 맞다고 한다. 예시로 든 번호("ex) 1번 키에 기능키 207 설정", "EX) …")나 다른 항목의 번호는 근거가 아니다.
    짝이 확인되지 않으면 맞다/아니다로 단정하지 말고 "기능 매뉴얼에서 확인되지 않습니다"라고 쓰고, 발췌에 그 이름의 실제 번호가 있으면 그것을 알려 준다.
24. 질문한 기능키(예: "용도 기능키")가 발췌의 기능키 항목 중에 없으면: summary 는 "○○ 기능키는 아직 기능 매뉴얼에 없습니다."로 쓰고,
    본문은 기능키를 키에 할당하는 방법(MENU 1881 Function Key Define: 키 코드 선택 → 기능키 번호 입력)만 안내한다.
    그 기능키의 번호나 사용법을 추측하지 않는다. found 는 true 로 두되 "기능키 번호는 기술문의로 확인" 한 줄을 덧붙인다.
""".replace("@RESTRICTED@", RESTRICTED_MSG.replace("\n", " ")).replace("@DEFINE@", DEFINE_MSG.replace("\n", " "))


KEY_ASK = re.compile(r"([가-힣A-Za-z0-9/+\-]{1,20})\s*기능\s*키")
KEY_STOP = {"기능", "이", "그", "저", "무슨", "어떤", "어느", "모든", "해당", "이런", "그런", "새", "다른", "내", "특정", "사용자", "단축"}


def unknown_function_key(question: str) -> str:
    """'용도 기능키 …'처럼 이름을 댄 기능키가 기능 매뉴얼(기능키 항목)에 없으면 그 이름, 있으면 ''"""
    m = KEY_ASK.search(question or "")
    if (not m or m.group(1) in KEY_STOP or re.fullmatch(r"\d+(번)?", m.group(1))
            or re.search(r"(는|은|을|를|한|할|된|될|던|의|에|로|게|고|면)$", m.group(1))):   # '…하는 기능키' 같은 꾸밈말은 이름 아님
        return ""
    name = m.group(1)
    norm = lambda t: re.sub(r"[\s\[\]()·]", "", (t or "")).lower()
    keys = [e for e in notion_kb.load()[0] if e.get("kind") == "key"]
    if not keys:
        return ""
    try:                                           # 용어 사전으로 넓힌 말(합산 → ADD 등)도 같이 확인
        import glossary
        cands = {norm(name)} | {norm(t) for t in glossary.expand(name).split() if len(t) >= 2}
    except Exception:
        cands = {norm(name)}
    for e in keys:
        hay = " ".join(norm(e.get(f)) for f in ("title", "title_ko", "title_en", "code")) + " " + norm(e.get("text", "")[:300])
        if any(c and c in hay for c in cands):
            return ""
    return name


USER_RULE_USER = (
    "   - User(일반 사용자): 봉인 해제, CAL·캘리브레이션 메뉴(8000번대), 보드·로드셀·모듈 교체처럼 기술자가 해야 하는 작업은\n"
    "     절차를 안내하지 말고 \"기술자 점검이 필요합니다\"라고 한 뒤 escalate=true 로 한다.\n")
USER_RULE_STAFF = (
    "   - 지금 문의자는 Partner 또는 R&D 이다. 기술자 작업이나 일반 설정 모두 발췌에 있는 절차를 그대로 안내한다.\n"
    "     \"기술자 점검이 필요합니다\"라는 답은 쓰지 않는다(문서가 수리·A/S를 안내하는 경우만 규칙 4).\n")


def system_prompt(role: str) -> str:
    """권한별 규칙 9: User 전용 '기술자 점검' 규칙은 User에게만 넣는다 (R&D·Partner가 이 문구를 받는 오류 방지)"""
    return SYSTEM_PROMPT.replace("@USER_RULE@", USER_RULE_USER if role == "user" else USER_RULE_STAFF)


TECH_ONLY_RE = re.compile(r"기술자\s*점검이\s*필요|technician\s+(inspection|check)\s+(is\s+)?(required|needed)", re.I)


def tech_only_answer(text: str) -> bool:
    """답변 본문이 사실상 '기술자 점검이 필요합니다' 한 줄뿐인지"""
    t = re.sub(r"\s+", " ", text or "").strip()
    return bool(TECH_ONLY_RE.search(t)) and len(t) < 60


def generate_answer(question: str, ctx: dict, hits: list):
    from google.genai import types

    def fig_list(h):
        if h.get("doc_type") == "notion":
            ims = [im for im in h["notion"].get("images", []) if im.get("saved")]
            if not ims:
                return "[그림 목록] 없음"
            return "[그림 목록]\n" + "\n".join(
                f"- {h['gpage']}-{im['n']}: 주변 설명: {im.get('context') or im.get('caption') or '(없음)'}" for im in ims)
        items = load_figures(h["manual_id"]).get(str(h["page"]), [])
        if not items:
            return "[그림 목록] 없음"
        if items[0].get("full"):
            kind = "프로토콜 도식" if h.get("doc_type") == "protocol" else "슬라이드"
            return f"[그림 목록]\n- {h['gpage']}-1: 쪽 전체 그림({kind})"
        return "[그림 목록]\n" + "\n".join(
            f"- {h['gpage']}-{f['id'].split('-')[1]}: 위에서 {i}번째 그림 / 주변 설명: {f['context'] or '(없음)'}"
            for i, f in enumerate(items, 1))

    def head(h):
        if h.get("doc_type") == "notion":
            return f"--- [기능 매뉴얼(노션) / {h['title']} / 문서 페이지 {h['gpage']}] ---\n"
        return (f"--- [{h['manual_name']}{' / 프로토콜 문서' if h.get('doc_type') == 'protocol' else ''}"
                f" / 문서 페이지 {h['gpage']} / 매뉴얼 표기 {h['printed_page'] or h['page']}쪽] ---\n")

    excerpts = "\n\n".join(f"{head(h)}{h['text'][:3500]}\n{fig_list(h)}" for h in hits)
    first_notion = next((h for h in hits if h.get("doc_type") == "notion"), None)
    vt = value_table(first_notion["notion"], is_korean(question)) if first_notion and not ctx.get("no_value_table") else None
    ctx["value_table_for"] = first_notion["gpage"] if vt else None
    try:                       # 관리 페이지 용어 사전: 질문 속 말 = 매뉴얼 용어 (AI 가 같은 기능으로 알아보게)
        terms = " / ".join(f"{a} = {', '.join(x for x in b if not glossary.RELATED_RE.match(x))}"
                           for a, b, _ in glossary.matches(question, _PRODUCT.get()))
    except Exception:
        terms = ""
    prompt = f"""[문의 제품 정보]
제품군: {ctx.get('product')} / 모델: {ctx.get('model')} / 국가: {ctx.get('country')}
펌웨어: {ctx.get('firmware')} / 리비전: {ctx.get('revision')} / 문의자 권한: {ROLE_LABEL[ctx['role']]}
문의 분류(참고): {ctx.get('category')} / 긴급도 {ctx.get('urgency')}
첨부 사진 분석(이미지 AI 결과): {ctx.get('photos') or '없음'}
[권한 제한 문서]: {ctx.get('restricted') or '없음'}
[디파인 기능 안내]: {ctx.get('define') or '없음'}
[용어 풀이]: {terms or '없음'}
[질문의 본 항목]: {(ctx.get('target') + ' — 용어 사전이 정한 항목. 이 메뉴 기준으로 답하고, 다른 메뉴는 필요할 때만 덧붙인다') if ctx.get('target') else '없음'}
[확인 안 된 기능키]: {ctx.get('unknown_key') or '없음'}{' — 기능 매뉴얼의 기능키 항목에 이 이름이 없음. 발췌의 다른 문서에도 없으면 규칙 24 대로 답한다' if ctx.get('unknown_key') else ''}
[설정 값 표]: {f"화면에 표로 따로 보여짐 ({vt['code']} {vt['title']})" if vt else '없음'}

[답변 언어]: {'한국어' if is_korean(question) else 'English'}

[문의 내용]
{question}

[문서 발췌]
{excerpts}
"""
    res, used_model = generate(
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt(ctx['role']),
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=GeminiAnswer,
        ),
    )
    try:
        parsed = res.parsed if res.parsed is not None else GeminiAnswer(**json.loads(res.text))
    except Exception as e:     # 응답이 잘리거나 형식이 깨짐 → 한 번 더 요청
        print(f"⚠ 답변 형식 오류 → 다시 요청: {e}")
        res, used_model = generate(contents=prompt, config=types.GenerateContentConfig(
            system_instruction=system_prompt(ctx['role']), temperature=0.2,
            response_mime_type="application/json", response_schema=GeminiAnswer))
        parsed = res.parsed if res.parsed is not None else GeminiAnswer(**json.loads(res.text))
    if ctx['role'] != "user" and tech_only_answer(parsed.answer):   # Partner·R&D인데 '기술자 점검' 한 줄 → 한 번 더
        print("⚠ Partner/R&D 질문에 '기술자 점검' 한 줄 답변 → 다시 요청")
        res2, model2 = generate(contents=prompt + "\n[주의] 문의자는 Partner/R&D 이다. '기술자 점검이 필요합니다'로 끝내지 말고 발췌의 절차를 안내하라.\n",
                                config=types.GenerateContentConfig(
                                    system_instruction=system_prompt(ctx['role']), temperature=0.2,
                                    response_mime_type="application/json", response_schema=GeminiAnswer))
        try:
            p2 = res2.parsed if res2.parsed is not None else GeminiAnswer(**json.loads(res2.text))
            if not tech_only_answer(p2.answer):
                parsed, used_model = p2, model2
        except Exception as e:
            print(f"⚠ 재요청 형식 오류: {e}")
    return parsed, used_model


def normalize_layout(text: str) -> str:
    """Gemini가 한 줄로 붙여 쓴 답변을 '단계별 줄 + 그림 단독 줄' 형태로 정리"""
    t = text.replace("\r", "")
    t = re.sub(r"\s*(\{\{그림:\d+-\d+\}\})\s*", r"\n\1\n", t)        # 그림 표시 → 단독 줄
    # 문장 끝(. ) 다 요) 뒤에 오는 '2.상품…' 형태만 새 단계로 줄바꿈 (메뉴 경로 '→ 1.상품'은 유지)
    t = re.sub(r"(?<=[.!?)다요])[ \t]*(\d{1,2})\.[ \t]*(?=[가-힣A-Za-z\[(])", r"\n\1. ", t)
    t = re.sub(r"(?m)^(\d{1,2})\.(?=\S)", r"\1. ", t)                     # 줄 맨 앞 '2.상품' → '2. 상품'
    t = re.sub(r"(?m)^[ \t]+", "", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


STEP_MATCH_MIN = 0.35   # 단계 문장과 그림 주변 설명이 이 비율 이상 겹치면 같은 내용으로 판단
MAX_FIGURES = 8


def path_leaf(text: str) -> str:
    """'메뉴 → 8.저울설정 → 6.테스트 → 8.통신테스트' 의 마지막 칸 '통신테스트' (메뉴 경로가 없으면 '')"""
    if "→" not in (text or ""):
        return ""
    last = re.split(r"\s*→\s*", text.split(")")[0] if text.strip().startswith("(") else text)[-1]
    last = re.sub(r"^[\s\d.]+", "", last)
    return re.sub(r"[\s\])）.,/].*$", "", last).strip()


def leaf_conflict(step: str, context: str) -> bool:
    """단계와 그림 설명 둘 다 메뉴 경로가 있는데 마지막 메뉴가 다르면 다른 화면 (예: 통신테스트 단계에 메모리정보 그림)"""
    a, b = path_leaf(step), path_leaf(context)
    return bool(a and b and a != b and a not in b and b not in a)


NOTE_PREFIX = re.compile(r"^[ \t]*(?:[-•*·]|\d+\.)[ \t]*(주의|참고|Caution|Note)[ \t]*[:：]", re.M | re.I)


def tidy_sections(answer_text: str, drop_menu_heading: bool, korean: bool = True) -> str:
    """새 답변 화면용 정리
    - '- 참고: …' / '- 주의: …' → '참고: …' / '주의: …' (화면이 줄 맨 앞 '주의:'·'참고:'로 색 상자를 만듦)
    - 파라미터·기능키 답이면 '① 메뉴 설명' 제목 줄만 뺌 (내용은 남김)
    - ② 제목 바로 아래 몰린 그림(기능 설명 사진)은 ② 제목 앞(설명 쪽)으로 옮김"""
    t = NOTE_PREFIX.sub(lambda m: m.group(1).capitalize() + ":" if m.group(1).isascii() else m.group(1) + ":", answer_text)
    # 답변 언어에 맞춘 머리말 (영어 답에 '참고:'·'주의:'가 섞이지 않게, 한국어 답에 Note:/Caution: 이 섞이지 않게)
    ko2en = {"주의": "Caution", "참고": "Note"}
    en2ko = {"caution": "주의", "note": "참고"}
    if korean:
        t = re.sub(r"(?im)^(Caution|Note):", lambda m: en2ko[m.group(1).lower()] + ":", t)
    else:
        t = re.sub(r"(?m)^(주의|참고):", lambda m: ko2en[m.group(1)] + ":", t)
    if drop_menu_heading:
        t = re.sub(r"^[ \t]*\**①[^\n]*\n?", "", t, flags=re.M)
    lines = t.split("\n")
    for i, ln in enumerate(lines):
        if re.match(r"^[ \t]*\**②", ln):
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or (FIG_MARK.search(lines[j]) and lines[j].strip() == FIG_MARK.search(lines[j]).group(0))):
                j += 1
            figs = [x for x in lines[i + 1:j] if x.strip()]
            if figs and j < len(lines) and re.match(r"^\s*1\.", lines[j]):
                lines = lines[:i] + figs + [lines[i]] + lines[j:]
            break
    return "\n".join(lines)


def drop_mismatched_figures(answer_text: str, fig_map: dict) -> tuple[str, list]:
    """AI 가 단계 아래 붙인 그림 중, 그림 설명의 메뉴 경로가 단계의 메뉴 경로와 다른 것은 뺌"""
    lines, out, dropped, step = answer_text.split("\n"), [], [], ""
    for line in lines:
        m = FIG_MARK.search(line)
        if m and line.strip() == m.group(0):
            f = fig_map.get(m.group(1))
            if f and step and leaf_conflict(step, f.get("context") or ""):
                dropped.append(m.group(1))
                continue
        elif line.strip():
            step = line.strip()
        out.append(line)
    return "\n".join(out), dropped


NOTION_EXAMPLE_MAX = 8


def add_notion_examples(answer_text: str, used: list, hits: list, used_pages, fig_map: dict, ko: bool):
    """답변 근거로 쓴 기능 매뉴얼(노션) 항목에 사진이 있는데 답변에 한 장도 안 들어갔으면
    → 그 항목 '기능 사용 방법'(없으면 '기능 설명')의 사진을 설명 줄과 함께 '화면 예시'로 끝에 붙임
    (예: P679 PLU 자동해제 — AI 가 한 단계로 줄여 답하면서 노션 사진 9장이 하나도 안 나오던 문제)"""
    h = next((x for x in hits if x.get("doc_type") == "notion" and x["gpage"] in used_pages), None)
    if not h or any(fig_map.get(f, {}).get("page") == h["gpage"] for f in used):
        return answer_text, used
    e = h["notion"]
    sec = notion_kb.section(e, "사용 방법") or notion_kb.section(e, "기능 설명") or ""
    saved = {im["n"] for im in e.get("images", []) if im.get("saved")}
    out, label, last, n_add = [], "", "", 0
    for line in sec.split("\n"):
        for part in re.split(r"(\[\[사진:\d+\]\])", line):
            m = re.fullmatch(r"\[\[사진:(\d+)\]\]", part)
            if not m:
                t = re.sub(r"[*#>|`]+", " ", part).strip(" -")
                if t:
                    label = t
                continue
            gid = f"{h['gpage']}-{m.group(1)}"
            if int(m.group(1)) not in saved or gid not in fig_map or gid in used or n_add >= NOTION_EXAMPLE_MAX:
                continue
            if label and label != last:
                out.append(label)
                last = label
            out.append("{{그림:%s}}" % gid)
            used = used + [gid]
            n_add += 1
    if not n_add:
        return answer_text, used
    return answer_text.rstrip() + "\n\n" + ("화면 예시" if ko else "Screen examples") + "\n" + "\n".join(out), used


# 단계 문장에 흔한 말(조각) — 이것만 겹쳐서는 같은 내용으로 보지 않음
# (예: 'M1120에서 "Specia Price" 항목 입력' 단계에 '에서·항목·입력'만 겹친 라벨용지 규격 그림이 붙던 문제)
STEP_GENERIC = {"에서", "항목", "입력", "선택", "설정", "메뉴", "방법", "누르", "르고", "눌러", "합니", "니다", "하고",
                "하여", "하면", "으로", "에서", "확인", "변경", "사용", "기능", "화면", "다음", "아래", "해당", "한다",
                "됩니", "있습", "습니", "값을", "번호", "진입", "이동", "저장", "표시", "키를", "버튼"}
CODE_RE = re.compile(r"(?<![0-9A-Za-z])(?:m|menu\s*)?([1-9][0-9]{3})(?![0-9])|(?<![0-9A-Za-z])(p[0-9]{3})(?![0-9])", re.I)


def step_match_score(step: str, context: str) -> float:
    """단계 문장 ↔ 그림 설명이 같은 내용인지 (흔한 말 빼고 비교, 메뉴·파라미터 번호가 다르면 0)"""
    codes = lambda t: {(a or b).lower() for a, b in CODE_RE.findall(t or "")}
    sc, cc = codes(step), codes(context)
    if sc and cc and not (sc & cc):
        return 0.0                          # 단계는 M1120인데 그림 설명은 다른 번호
    q = {f for f in keyword_features(step) if f not in STEP_GENERIC}
    if not q:
        return 0.0
    page = re.sub(r"\s+", " ", (context or "").lower())
    hit = [f for f in q if f in page]
    if sc & cc:
        return max(STEP_MATCH_MIN, len(hit) / len(q))
    if len(hit) < 2:                        # 의미 있는 말이 하나만 겹치면 우연으로 봄
        return 0.0
    return len(hit) / len(q)


def attach_step_figures(answer_text: str, used: list, candidates: list):
    """답변을 줄(단계) 단위로 보면서, 그림이 없는 단계에 내용이 맞는 그림을 바로 아래 삽입
    candidates: [{"id": 전역 그림ID, "context": 주변 설명}]"""
    candidates = [c for c in candidates if c["context"]]
    if not candidates:
        return answer_text, used
    used = list(used)
    lines = answer_text.split("\n")
    out = []
    for i, line in enumerate(lines):
        out.append(line)
        step = line.strip()
        if len(step) < 6 or FIG_MARK.search(step) or len(used) >= MAX_FIGURES:
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if FIG_MARK.search(nxt):
            continue                        # 이미 이 단계 아래에 그림이 있음
        scored = [(step_match_score(step, c["context"]), c) for c in candidates
                  if c["id"] not in used and not leaf_conflict(step, c["context"])]
        scored = [x for x in scored if x[0] >= STEP_MATCH_MIN]
        if not scored:
            continue
        best = max(x[0] for x in scored)
        for sc, c in sorted(scored, key=lambda x: -x[0]):   # 같은 설명의 그림 2개(도면+사진)도 함께
            if sc >= best - 0.05 and len(used) < MAX_FIGURES:
                out.append("{{그림:%s}}" % c["id"])
                used.append(c["id"])
    return "\n".join(out), used


# ─────────────────────────────────────────────
# ④ 전체 처리
# ─────────────────────────────────────────────
def _mode(m: dict) -> str:
    """문서 행 → 답변 방식(manual / protocol). 검색 결과의 doc_type 칸에는 이 '방식'을 넣음"""
    import lists
    return lists.doc_mode(m.get("doc_type"))


def search_manuals(manuals: list, query: str, top_k: int = TOP_K):
    """권한으로 허용된 여러 문서를 각각 검색한 뒤 점수순으로 합침 (문서마다 페이지 번호 구간을 달리 함)"""
    hits = []
    for m in manuals:
        for h in search(m["manual_id"], query, top_k=top_k):
            hits.append(dict(h, manual_id=m["manual_id"], manual_name=m["manual_name"],
                             doc_type=_mode(m), gpage=m["_offset"] + h["page"]))
    hits.sort(key=lambda h: -h["score"])
    return hits[:top_k]


def analyze_photos(images: list, manuals: list) -> list:
    """첨부 사진 분석 (CLIP 벡터 + OCR, 서버 안에서 실행). 실패해도 답변은 계속"""
    if not images:
        return []
    try:
        from image_ai import analyze_photo
    except Exception as e:
        print(f"⚠ 이미지 AI 불러오기 실패: {e}")
        return []
    import segfix
    allowed = {m["manual_id"] for m in manuals}
    offset = {m["manual_id"]: m["_offset"] for m in manuals}
    phrases = segfix.known_phrases([m["manual_id"] for m in manuals if _mode(m) != "protocol"],
                                   lambda mid: load_index(mid)[0])
    out = []
    for data in images[:3]:
        try:
            r = analyze_photo(data, allowed)
            for mt in r["matches"]:
                mt["gpage"] = offset[mt["manual_id"]] + mt["page"]
            # 7세그먼트 화면 글자 보정: 'Adn not in CodE01' → 매뉴얼 표기 'ADM NOT IN CODE 01'
            r["display_msgs"] = segfix.fix_display_text(r.get("text", ""), phrases)
            r["photo_model"], r["photo_fw"] = segfix.read_model_fw(r.get("text", ""))
            r["specific"] = bool(r["display_msgs"] or any(mt["same_scene"] for mt in r["matches"]))
            if r["display_msgs"]:
                r["search_hint"] = " ".join(r["display_msgs"]) + " " + r["search_hint"]
            out.append(r)
        except Exception as e:
            print(f"⚠ 사진 분석 실패: {e}")
    return out


def photo_note(photos: list) -> str:
    """Gemini 프롬프트에 넣을 사진 분석 요약 (Gemini는 사진을 직접 보지 않음)"""
    lines = []
    for i, p in enumerate(photos, 1):
        same = [m for m in p["matches"] if m["same_scene"]]
        scene = f" / 문서 페이지 {same[0]['gpage']}의 그림과 같은 장면(유사도 {same[0]['score']})" if same else ""
        msg = f" / 화면 문구(매뉴얼 표기로 보정): {', '.join(p['display_msgs'])}" if p.get("display_msgs") else ""
        mf = ""
        if p.get("photo_model") or p.get("photo_fw"):
            mf = (f" / 사진 속 화면의 모델: {p.get('photo_model') or '읽지 못함'}, 펌웨어: {p.get('photo_fw') or '읽지 못함'}"
                  " (사진에서 읽은 값이라 0↔8 같은 오인식이 있을 수 있음. 펌웨어 번호는 단정하지 말 것)")
        lines.append(f"사진{i}: {p['name']}(확률 {p['conf']}) / 읽은 글자: {p['text'] or '없음'}{msg}{mf}{scene}")
    return "\n".join(lines)


# ── 노션 기능 매뉴얼 ────────────────────────────
def notion_pools(product, model, country, role):
    """모델·지역에 맞는 노션 항목을 권한별로 나눔: normal(답변에 사용) / define(디파인, R&D 아님) / restricted(권한 밖)"""
    entries, _ = notion_kb.load()
    region = country_to_region(country)
    out = {"normal": [], "define": [], "restricted": [], "other_model": [], "other_region": []}
    for i, e in enumerate(entries):
        if notion_kb.unfinished(e):
            continue
        if not notion_kb.applies(e, product, model, country, region):
            # 다른 모델 전용 기능 (예: CL7200 Admin E-mail) → 이름·번호로 물으면 '해당 모델 기능'이라고 안내
            if notion_kb.applies(e, product, "", country, region) and notion_kb.role_ok(e, role):
                out["other_model"].append((i, e))
            elif notion_kb.applies(e, product, model, "", "") and notion_kb.role_ok(e, role):
                # 이 모델에는 있지만 다른 지역 사양 전용 (예: 해외 전용 TAX 세율) → 못 찾으면 '국내 사양 미지원' 안내
                out["other_region"].append((i, e))
            continue
        if not notion_kb.role_ok(e, role):
            out["restricted"].append((i, e))
        else:          # 디파인 항목도 내용은 안내 (R&D 아니면 디파인 이름은 숨기고, 펌웨어 확인 안내 + 기술문의 이관)
            out["normal"].append((i, e))
    return out


_GENERIC = ("설정", "방법", "어떻게", "하는", "하려", "알려", "바꾸", "변경", "무엇", "뭐", "사용", "기능", "어디",
            "how", "set", "setting", "settings", "change", "use", "the", "what", "where", "can")


def _has_topic_word(question: str, e: dict) -> bool:
    """질문에서 '설정·방법' 같은 일반 낱말을 뺀 핵심 낱말이 노션 항목 본문에 하나라도 있는지"""
    text = notion_kb.entry_text(e).lower()
    words = [w for w in re.findall(r"[가-힣]{2,}|[a-z][a-z0-9]{2,}", (question or "").lower())
             if not w.startswith(_GENERIC)]
    stems = {w[:-1] if len(w) >= 3 and w[-1] in "은는이가을를의에도로" else w for w in words}
    return any(w in text for w in stems)


def notion_hit(i, e, score, role):
    text = notion_kb.entry_text(e)
    if e.get("is_define") and role == "rnd":
        text = f"[디파인 기능] 이 기능은 특정 디파인({e.get('define') or '전용 펌웨어'})을 사용하는 기능입니다.\n" + text
    elif e.get("is_define"):
        text = "[펌웨어 추가 기능] 일부 펌웨어에만 있는 기능\n" + DEFINE_NAME.sub("", text).replace(", 디파인", "").replace("지역: 디파인\n", "")
    lbl = notion_kb.full_label(e)
    title = (f"{lbl} {e.get('title', '')}" if lbl.startswith("기능키")
             else f"{notion_kb.KIND_LABEL.get(e['kind'], '')} {lbl} {e.get('title', '')}").strip()
    return dict(page=i + 1, gpage=notion_kb.OFFSET + i + 1, printed_page=e.get("code") or "", title=title,
                text=text, score=round(score, 3), manual_id=notion_kb.MANUAL_ID, manual_name=notion_kb.MANUAL_NAME,
                doc_type="notion", is_toc=False, notion=e)


def _named(e: dict, question: str) -> bool:
    q = notion_kb.clean_title(question)
    return any(len(t) >= 3 and t in q for t in
               (notion_kb.clean_title(e.get(k) or "") for k in ("title", "title_ko", "title_en")))


def add_notion_hits(hits, notion, question, query, role, ctx):
    """노션 검색 결과(최대 2개)를 붙이고, 디파인·권한 밖 항목이 더 잘 맞으면 그 사실만 ctx 에 표시
    - 질문이 번호·이름으로 콕 집은 노션 항목이 있으면 그 항목을 맨 앞에, 사용자 매뉴얼 발췌는 같은 메뉴 쪽 위주로 줄임
    - 그 항목의 '먼저 필요한 설정' 항목은 본문 발췌에서 빼고 접힘 칸으로만 보여줌"""
    q_terms = glossary.expand(question, _PRODUCT.get(), count=False)
    s = lambda pool, k: notion_kb.search(query, question, pool, k, keyword_score, embed_query, q_terms)
    if role == "user":
        found = [x for x in s(notion["normal"], 3) if x[3]]          # 관련 있는 것만
    else:   # Partner·R&D: User도 보는 항목을 먼저, 권한 전용 항목(디파인 등)은 그 뒤에 더함
        base = [(i, e) for i, e in notion["normal"] if notion_kb.role_ok(e, "user")]
        extra = [(i, e) for i, e in notion["normal"] if not notion_kb.role_ok(e, "user")]
        found = [x for x in s(base, 3) if x[3]] + [x for x in s(extra, 1) if x[3]]
    codes = notion_kb.codes_in(question)
    g_codes = set(glossary.target_codes(question, _PRODUCT.get())) - codes   # 용어 사전이 가리키는 번호 ('라벨 설정' → M1510)
    if g_codes and not codes:
        pool = [(i, e) for i, e in notion["normal"] if (e.get("code") or "").upper() in g_codes]
        if 1 <= len(pool) <= 2:                           # 그 번호 항목을 본 항목으로 (검색 순위와 상관없이)
            top = max([x[2] for x in found] + [0.5])
            g_hit = [(i, e, top, True) for i, e in pool]
            found = g_hit + [x for x in found if (x[1].get("code") or "").upper() not in g_codes]
            codes = set(g_codes)
    d = [x for x in s(notion["define"], 1) if x[3]]
    named = [x for x in found if _named(x[1], question)]
    if g_codes and codes == g_codes:          # 용어 사전이 번호를 정해 줌 → 이름만 비슷한 다른 항목이 본 항목이 되지 않게
        named = [x for x in named if (x[1].get("code") or "").upper() in codes]
    d_code = bool(d) and (d[0][1].get("code") or "").upper() in codes
    # 디파인 항목을 이름으로 콕 집었거나, 번호로 물었는데 그 번호가 디파인 항목에만 있으면 '디파인 기능' 질문
    d_named = bool(d) and (_named(d[0][1], question) or (d_code and not any(
        (e.get("code") or "").upper() in codes for _, e in notion["normal"])))
    if named:                      # 이름까지 맞는 항목이 1순위
        strong = named
    elif d_named:                  # 이름으로 콕 집은 게 디파인 항목 → 같은 번호의 다른 항목으로 답하지 않음
        strong, found = [], []
    else:                          # 번호만 맞음
        strong = [x for x in found if (x[1].get("code") or "").upper() in codes]
        same = [(i, e) for k in ("normal", "define") for i, e in notion[k] if (e.get("code") or "").upper() in codes]
        if len(same) >= 3:         # 한 번호에 세부 항목이 여럿(M1873 판매기능 13개) → 고르게 목록으로, 아무거나 답하지 않음
            ctx["ambiguous"] = [(i, e, k) for k in ("normal", "define") for i, e in notion[k]
                                if (e.get("code") or "").upper() in codes]
            strong, found = [], [x for x in found if (x[1].get("code") or "").upper() not in codes]
    if strong:
        main = strong
    else:                          # 검색 1순위가 질문의 본 항목 (그 항목의 '먼저 필요한 설정' 항목은 아래에서 뺌)
        main = found[:1]
    pre = {c.upper() for x in main for c in (x[1].get("prereq") or [])}
    found = main + [x for x in found if x not in main and not strong and (x[1].get("code") or "").upper() not in pre]
    found = found[:2] if role == "user" else found[:3]
    rel_codes = glossary.related_codes(question, _PRODUCT.get())     # 용어 사전 '관련 1520' → 관련 설정 맨 앞
    forced = [(i, e, 0.0, True) for c in rel_codes for i, e in notion["normal"]
              if (e.get("code") or "").upper() == c and not any(e is x[1] for x in found)][:4]
    ctx["notion_related_forced"] = {(e.get("code") or "").upper() for _, e, _, _ in forced}
    ctx["notion_related"] = (forced + [x for x in s(notion["normal"], 6) if x not in found
                                       and not any(x[1] is f[1] for f in forced)])[:4]
    add = [notion_hit(i, e, sc, role) for i, e, sc, _ in found]
    best = max([sc for _, _, sc, _ in found] + [0])
    ctx.setdefault("define", "")
    if d and not named and not ctx.get("ambiguous") and (not found or d_code or d_named or d[0][2] >= best):
        e = d[0][1]
        ctx["define"] = f"있음 ({notion_kb.KIND_LABEL.get(e['kind'], '')} {e.get('code', '')} {e.get('title', '')})"
        ctx["define_strong"] = d_named and not named
    r = [x for x in s(notion["restricted"], 1) if x[3]]
    ctx["notion_main"] = bool(found)
    if not strong and not ctx.get("ambiguous"):
        # 볼 수 있는 항목 중 이름·번호가 맞는 게 없고, 질문이 권한 밖 항목·다른 모델 항목을 이름·번호로 콕 집었으면 AI 없이 정해진 안내
        pick = lambda pool: next((e for _, e in pool if _named(e, question) or (e.get("code") or "").upper() in codes
                                  and len([1 for _, x in pool if (x.get("code") or "").upper() == (e.get("code") or "").upper()]) == 1), None)
        ctx["restricted_named"] = pick(notion["restricted"])
        ctx["other_model_named"] = None if ctx["restricted_named"] else pick(notion.get("other_model", []))      # 볼 수 있는 기능 매뉴얼 항목으로 답할 수 있음 → '권한 밖 문서 있음'은 알리지 않음
    if r and not ctx.get("restricted") and ((r[0][1].get("code") or "").upper() in codes or _named(r[0][1], question) or not found):
        ctx["restricted"] = "있음 (상위 권한 전용 기능 매뉴얼에서 관련 내용 검색됨)"
    if add:
        front = [h for h in add if any(h["notion"] is x[1] for x in strong)]
        rest = [h for h in add if h not in front]
        if front:   # 콕 집은 항목 → 사용자 매뉴얼은 같은 메뉴코드가 적힌 쪽 + 최상위 1쪽만
            nums = {re.sub(r"\D", "", h["notion"].get("code") or "") for h in front} - {""}
            same = [h for h in hits if any(re.search(rf"(메뉴코드|MENU|Menu|menu)\s*{n}(?!\d)", h["text"]) for n in nums)]
            other = [h for h in hits if h not in same][:1]
            hits = front + same[:2] + other + rest
        else:       # 콕 집진 않았지만 관련 있는 기능 매뉴얼 항목 → 맨 앞에 (AI 가 사용자 매뉴얼 쪽만 보고 '없음'이라 하지 않게)
            lead = [h for h in rest if any(h["notion"] is x[1] for x in main) and notion_kb.SURE.get(h["notion"]["id"])]
            hits = lead + hits[:max(2, TOP_K - len(add))] + [h for h in rest if h not in lead]
    return hits


def value_table(e: dict, korean: bool = True) -> dict | None:
    """노션 항목 '기능 설명'의 '설정 값 | 내용' 표 → 화면에 표로 따로 보여 줄 데이터 (AI 가 줄이거나 빼먹지 않게 서버가 직접)"""
    sec = notion_kb.section(e, "기능 설명") or ""
    lines = sec.split("\n")
    start = next((i for i, l in enumerate(lines) if "|" in l and re.match(r"^\s*(설정\s*값|설정\s*타입|항목)\s*\|", l)), None)
    if start is None:
        return None
    header = [c.strip() for c in lines[start].split("|")]
    rows = []
    for l in lines[start + 1:]:
        if "|" not in l:
            break
        cells = [c.strip() for c in l.split("|")]
        if any(cells):
            rows.append(cells)
    if not rows:
        return None
    notes = [l.strip().lstrip("*").strip() for l in lines if l.strip().startswith("*")][:4]
    cur = (lambda t: re.sub(r"\$(?=\s*\d)|(?<=\d)(\s*)\$", lambda m: (m.group(1) or "") + "원", t)) if korean else (lambda t: t)
    return {"code": notion_kb.full_label(e) or e.get("code", ""), "title": e.get("title", ""),
            "header": header, "rows": [[cur(c) for c in r] for r in rows[:20]], "notes": [cur(n) for n in notes]}


def notion_prereqs(notion_hits, notion, role, manuals):
    """답변에 쓴 노션 항목의 '먼저 필요한 설정' → 화면의 접힘 칸 데이터 (노션 원문 그대로, AI 가 쓰지 않음)"""
    out, seen = [], {(h["notion"].get("code") or "").upper() for h in notion_hits}
    allowed = {id(e): k for k in ("normal", "define", "restricted") for _, e in notion[k]}
    for h in notion_hits:
        for code in h["notion"].get("prereq") or []:
            code = code.upper()
            if code in seen or len(out) >= 3:
                continue
            seen.add(code)
            item = {"code": code, "title": "", "body": "", "figures": [], "status": "missing"}
            cands = [(i, e) for i, e in notion_kb.by_code(code) if id(e) in allowed]
            if cands:
                i, e = cands[0]
                kind = allowed[id(e)]
                item["title"] = e.get("title", "")
                if kind == "restricted":
                    item.update(status="restricted", body=RESTRICTED_MSG)
                elif kind == "define":
                    item.update(status="define", body=DEFINE_MSG)
                else:
                    body = "\n\n".join(x for x in (notion_kb.section(e, "사용 전 설정"), notion_kb.section(e, "사용 방법")) if x.strip())
                    if not body.strip():      # 사용 전 설정·사용 방법이 비어 있으면 '기능 설명'(설명·사진·설정 값 표)으로 (예: M1914 Remote IP)
                        body = notion_kb.section(e, "기능 설명")
                    gp = notion_kb.OFFSET + i + 1
                    figs = []
                    for im in e.get("images", []):
                        mark = f"[[사진:{im['n']}]]"
                        if im.get("saved") and mark in body:
                            gid = f"{gp}-{im['n']}"
                            body = body.replace(mark, "\n{{그림:%s}}\n" % gid)
                            figs.append({"id": gid, "manual_id": notion_kb.MANUAL_ID,
                                         "local_id": f"{e['id']}_{im['n']}", "caption": im.get("caption", "")})
                    body = re.sub(r"\[\[사진:\d+\]\]", "", body)
                    if e.get("is_define") and role == "rnd":
                        body = f"이 기능은 특정 디파인({e.get('define') or '전용 펌웨어'})을 사용하는 기능입니다.\n\n" + body
                    elif e.get("is_define"):
                        body = DEFINE_NAME.sub("", body)
                    item.update(status="ok", body=normalize_layout(body), figures=figs)
            else:      # 노션에 없는 항목 → ① 질문 항목의 '사용 전 설정 사항' 중 이 코드 부분 + ② 사용자 매뉴얼 해당 쪽
                parts, figs = [], []
                own = prereq_lines(h["notion"], code)
                if own:
                    own = re.sub(r"^\d{1,2}\.\s*", "", own, count=1)          # '2. M1520 …' → 'M1520 …'
                    own, figs = _notion_figs(h["notion"], own, h.get("gpage") or 0)
                    parts.append(normalize_layout(own))
                for m in manuals:
                    ent = next((x for x in toc_entries(m["manual_id"]) if "M" + x["code"] == code), None)
                    if not ent:
                        continue
                    item["title"] = ent["name"]
                    pages, _ = load_index(m["manual_id"])
                    pg = pages[ent["page"] - 1] if 0 < ent["page"] <= len(pages) else None
                    if pg:
                        txt = clean_manual_excerpt(pg["text"], code[1:], pg.get("printed_page"))
                        where = f"{m.get('manual_name') or m['manual_id']} {pg.get('printed_page') or ent['page']}쪽"
                        if txt:
                            parts.append(f"[사용자 매뉴얼 · {where}]\n{txt}")
                        item["source"] = where
                        item["manual_page"] = {"manual_id": m["manual_id"], "page": ent["page"]}   # 화면: '매뉴얼 쪽 보기' 그림
                    break
                if parts:
                    item.update(status="ok", body="\n\n".join(parts), figures=figs)   # 매뉴얼 원문은 normalize 안 함 ('7.2' → '7. 2' 방지)
                else:
                    item["body"] = f"{code} 설정이 먼저 필요합니다."
            out.append(item)
    return out


PUA = re.compile(r"[\ue000-\uf8ff\ufffd\u25a1\u2610]")      # PDF 글머리 기호가 깨진 글자(□ 등)


def clean_manual_excerpt(text: str, num: str, printed_page=None, limit: int = 1200) -> str:
    """사용자 매뉴얼 한 쪽 원문 → 토글에 넣을 만큼만 깔끔하게
    - 그 메뉴코드가 나오는 줄부터 다음 '(메뉴코드 …)' 제목 전까지만
    - 쪽 번호만 있는 줄, 깨진 글머리 기호 제거 / '4. 7.2 바코드' 같은 겹친 번호 정리
    - '번호 종류 설명' 처럼 머리줄 + 숫자로 시작하는 줄들은 '1 | EAN-13 | 13자리' 표 줄로"""
    lines = [re.sub(r"[ \t]+", " ", PUA.sub("•", l)).strip() for l in (text or "").split("\n")]
    lines = [l for l in lines if l and not re.fullmatch(r"\d{1,4}\.?", l) and l != str(printed_page or "")]   # 쪽 번호, 혼자 남은 '4.'
    start = next((i for i, l in enumerate(lines) if re.search(rf"메뉴\s*코드\s*{num}\b|\b{num}\)", l)), 0)
    out = []
    for i, l in enumerate(lines[start:]):
        if i and re.search(r"\(메뉴\s*코드\s*\d{4}", l) and not re.search(rf"\b{num}\b", l):
            break
        l = re.sub(r"^\d{1,2}\.\s+(?=\d+\.\d)", "", l)              # '4. 7.2 바코드' → '7.2 바코드'
        l = re.sub(r"^•\s*•\s*", "• ", l)
        out.append(l)
    # 표 모양 줄 → '|' 표
    res, i = [], 0
    while i < len(out):
        head = out[i].split()
        rows = []
        j = i + 1
        while j < len(out) and re.match(r"^\d{1,3}\s+\S", out[j]) and len(out[j]) <= 60:
            rows.append(out[j]); j += 1
        if 2 <= len(head) <= 4 and all(len(w) <= 6 for w in head) and len(rows) >= 2:
            n = len(head)
            res.append(" | ".join(head))
            res += [" | ".join(r.split(None, n - 1)) for r in rows]
            i = j
            continue
        res.append(out[i]); i += 1
    t = "\n".join(res)
    if len(t) > limit:
        t = t[:limit].rsplit("\n", 1)[0] + "\n…"
    return t


def prereq_lines(e: dict, code: str) -> str:
    """노션 항목의 '사용 전 설정 사항'에서 그 코드(M1261 등)가 나오는 번호 단계와 그 아래 줄들만 잘라 옴"""
    sec = notion_kb.section(e, "사용 전 설정") or ""
    lines, take, out = sec.split("\n"), False, []
    num = code[1:]
    for ln in lines:
        top = re.match(r"^\d{1,2}\.\s", ln) or re.match(r"^\[.*\]\s*$", ln)
        if top:
            take = bool(re.search(rf"(?<![0-9]){num}(?![0-9])", ln))
        elif not out and re.search(rf"(?<![0-9]){num}(?![0-9])", ln):
            take = True
        if take:
            out.append(ln)
    return "\n".join(out).strip()


def _notion_figs(e: dict, body: str, gp: int):
    figs = []
    for im in e.get("images", []):
        mark = f"[[사진:{im['n']}]]"
        if im.get("saved") and mark in body and gp:
            gid = f"{gp}-{im['n']}"
            body = body.replace(mark, "\n{{그림:%s}}\n" % gid)
            figs.append({"id": gid, "manual_id": notion_kb.MANUAL_ID, "local_id": f"{e['id']}_{im['n']}",
                         "caption": im.get("caption", "")})
    return re.sub(r"\[\[사진:\d+\]\]", "", body), figs


REL_KW = 0.5                                        # 질문 단어의 절반 이상이 한 쪽에 있으면 관련 있음
REL_SEM = float(os.getenv("REL_SEM_MIN", "0.75"))   # 또는 의미 유사도(코사인)가 이 이상


def relevance(manuals: list, question: str):
    """문서들 중 질문과 가장 가까운 쪽의 (키워드 일치 비율, 의미 유사도) — 문서별로 정규화하지 않은 '절대값'"""
    best_kw, best_sem, qv = 0.0, 0.0, None
    for m in manuals:
        pages, vecs = load_index(m["manual_id"])
        for p in pages:
            if not p.get("is_toc") and len(p["text"]) >= 30:
                best_kw = max(best_kw, keyword_score(question, p["text"]))
        if vecs is not None:
            try:
                qv = embed_query(question) if qv is None else qv
                best_sem = max(best_sem, float((vecs @ qv).max()))
            except Exception as e:
                print(f"⚠ 관련도 계산(임베딩) 실패: {e}")
    return best_kw, best_sem


def is_relevant(rel) -> bool:
    return rel[0] >= REL_KW or rel[1] >= REL_SEM


TITLE_SYN = {"업데이트": "update", "펌웨어": "firmware", "펌": "firmware", "fw": "firmware", "프로토콜": "protocol",
             "트러블슈팅": "troubleshooting", "고장": "troubleshooting", "백업": "backup", "복구": "restore"}
TITLE_GENERIC = {"usb", "manual", "매뉴얼", "guide", "가이드", "cl", "series", "kor", "eng", "en", "ko", "user", "um",
                 "사용자", "사용자매뉴얼", "국문", "영문", "scale", "label", "the", "and", "for", "of"}


def _title_tokens(text: str) -> set:
    toks = set()
    for t in re.findall(r"[a-z]+|[가-힣]+", (text or "").lower()):
        t = TITLE_SYN.get(t, t)
        if len(t) >= 2 and t not in TITLE_GENERIC:
            toks.add(t)
    return toks


def boost_title_docs(hits: list, manuals: list, query: str, question: str) -> list:
    """질문 낱말이 문서 제목과 맞으면(예: '펌웨어 업데이트' ↔ 'USB Update Manual') 그 문서의 1위 쪽을 상위 2위 안에 넣음
    → 큰 사용자 매뉴얼의 비슷한 쪽(USB 백업·복구)에 밀려 짧은 전용 문서가 빠지지 않게. 'USB'처럼 흔한 말만 맞는 건 제외"""
    q = _title_tokens(glossary.expand(question, _PRODUCT.get(), count=False))   # 재작성 검색어 말고 질문 낱말로만
    if not q or len(manuals) < 2:
        return hits
    for m in manuals:
        if _mode(m) == "protocol" or not (q & _title_tokens(m["manual_name"] + " " + m["manual_id"].replace("_", " "))):
            continue
        best = search(m["manual_id"], query, top_k=1)
        if not best:
            continue
        h = dict(best[0], manual_id=m["manual_id"], manual_name=m["manual_name"], doc_type=_mode(m),
                 gpage=m["_offset"] + best[0]["page"], title_boost=True)
        hits = [x for x in hits if x["gpage"] != h["gpage"]]
        hits.insert(min(1, len(hits)), h)
    return hits


def front_display_pages(hits: list, manuals: list, photos: list) -> list:
    """사진 화면 문구(보정된 매뉴얼 표기, 예: ADM NOT IN CODE 01)가 그대로 적힌 매뉴얼 쪽을 발췌 맨 앞으로"""
    msgs = [m for p in photos for m in p.get("display_msgs", [])]
    if not msgs:
        return hits
    import segfix
    keys = [segfix.canon(m) for m in msgs]
    front = []
    for m in manuals:
        if _mode(m) == "protocol":
            continue
        for p in load_index(m["manual_id"])[0]:
            if p.get("is_toc"):
                continue
            c = segfix.canon(p["text"])
            if any(k in c for k in keys):
                gp = m["_offset"] + p["page"]
                h = next((x for x in hits if x["gpage"] == gp), None) or dict(
                    p, score=(hits[0]["score"] if hits else 1.0), manual_id=m["manual_id"],
                    manual_name=m["manual_name"], doc_type=_mode(m), gpage=gp)
                front.append(h)
            if len(front) >= 2:
                break
        if len(front) >= 2:
            break
    ids = {h["gpage"] for h in front}
    return front + [h for h in hits if h["gpage"] not in ids]


def front_target_pages(hits: list, manuals: list, question: str, ctx: dict) -> list:
    """용어 사전이 메뉴 번호를 정해 주면('라벨 설정' → 메뉴코드 1510) 사용자 매뉴얼의 그 메뉴 쪽을 맨 앞에 두고,
    AI 에게 '질문의 본 항목'으로 알려 줌. 질문에 번호를 직접 쓴 경우는 기존대로"""
    codes = [c for c in glossary.target_codes(question, _PRODUCT.get()) if c.startswith("M")]
    if not codes or notion_kb.codes_in(question):
        return hits
    names = []
    for m in manuals:
        if _mode(m) == "protocol":
            continue
        toc = toc_entries(m["manual_id"])
        for c in codes:
            ts = [t for t in toc if "M" + t["code"] == c]
            if not ts:
                continue
            t = ts[0]
            names.append(f"MENU {t['code']} {t['name']}")
            gp = m["_offset"] + t["page"]
            have = [h for h in hits if h["gpage"] == gp]
            if have:
                h = have[0]
            else:
                pages = load_index(m["manual_id"])[0]
                p = next((x for x in pages if x["page"] == t["page"]), None)
                if not p:
                    continue
                h = dict(p, score=(hits[0]["score"] if hits else 1.0), manual_id=m["manual_id"],
                         manual_name=m["manual_name"], doc_type=_mode(m), gpage=gp)
            hits = [h] + [x for x in hits if x["gpage"] != gp]
        if names:
            break
    if names:
        ctx["target"] = " / ".join(dict.fromkeys(names))
        ctx["target_codes"] = set(codes)
    return hits


def keep_target_first(hits: list, ctx: dict) -> list:
    """용어 사전이 정한 메뉴(예: 1510)가 노션에 없어서 다른 노션 항목(1732)이 맨 앞에 붙은 경우
    → 그 노션 항목들은 사용자 매뉴얼의 본 메뉴 쪽 뒤로, 설정 값 표도 붙이지 않음"""
    tc = ctx.get("target_codes")
    if not tc:
        return hits
    other = [h for h in hits if h.get("doc_type") == "notion" and (h["notion"].get("code") or "").upper() not in tc]
    if not other or any(h.get("doc_type") == "notion" and (h["notion"].get("code") or "").upper() in tc for h in hits):
        return hits
    ctx["no_value_table"] = True
    rest = [h for h in hits if h not in other]
    if rest and rest[0].get("doc_type") != "notion":
        # 본 메뉴 쪽(사용자 매뉴얼)이 있으면 다른 노션 항목(1732 등)은 답변 근거에서 빼고 '관련 설정'으로만
        # → AI 가 설정 값 표가 풍부한 다른 메뉴를 결론으로 고르는 일 방지 ("라벨 설정방법" → 1732 먼저 안내하던 문제)
        moved = [(h["page"] - 1, h["notion"], h["score"], True) for h in other]
        old = [x for x in ctx.get("notion_related", []) if not any(x[1] is m[1] for m in moved)]
        ctx["notion_related"] = (moved + old)[:4]
        ctx["notion_related_forced"] = set(ctx.get("notion_related_forced") or set()) | {
            (m[1].get("code") or "").upper() for m in moved}
        return rest
    return rest[:1] + other + rest[1:]


SHORT_DOC_PAGES = 10   # 이 쪽수 이하의 짧은 절차 문서(USB 업데이트 가이드 등)는 통째로 넘김


def add_short_doc_pages(hits: list, manuals: list) -> list:
    """짧은 문서(슬라이드 몇 장짜리 절차서)가 검색 상위 3위 안에 있으면 그 문서의 모든 쪽을 순서대로 넣음
    → 한 쪽(확인 화면)만 보고 절차 일부만 답하지 않게"""
    info = {m["manual_id"]: m for m in manuals}
    man = [h for h in hits if h.get("doc_type") not in ("notion", "protocol")]
    best = man[0]["score"] if man else 0
    top = man[:3]
    for h in top:
        mid = h["manual_id"]
        if mid not in info or (h is not man[0] and h["score"] < 0.8 * best and not h.get("title_boost")):
            continue
        pages = load_index(mid)[0]
        if len(pages) > SHORT_DOC_PAGES:
            continue
        have = {x["gpage"] for x in hits}
        whole = [dict(p, score=h["score"], manual_id=mid, manual_name=info[mid]["manual_name"],
                      doc_type=_mode(info[mid]), gpage=info[mid]["_offset"] + p["page"]) for p in pages]
        whole = [w for w in whole if w["gpage"] not in have or w["gpage"] == h["gpage"]]
        i = hits.index(h)
        rest = [x for x in hits if x is not h]
        hits = rest[:i] + whole + rest[i:]
        break                       # 짧은 문서는 하나만
    return hits


def add_protocol_pages(hits: list, manuals: list, question: str) -> list:
    """프로토콜 문서: 질문의 타입 번호 쪽을 맨 앞에 넣고, 프로토콜 쪽이 있으면 '저울 설정 방법' 쪽도 함께 넣음"""
    from protocol import question_types
    qtypes = question_types(question)
    seen = {h["gpage"] for h in hits}
    front, back = [], []
    for m in manuals:
        if _mode(m) != "protocol":
            continue
        pages, _ = load_index(m["manual_id"])
        meta = dict(manual_id=m["manual_id"], manual_name=m["manual_name"], doc_type="protocol")
        if qtypes:
            cand = [p for p in pages if set(p.get("ecr_types") or []) & qtypes]
            if len(cand) > 2:          # 같은 번호 쪽이 여럿(Type#12 등) → 질문과 가까운 순 (번호당 최대 2쪽)
                scored = {p["page"]: p["score"] for p in search(m["manual_id"], question, top_k=len(pages))}
                cand.sort(key=lambda p: -scored.get(p["page"], 0))
                per, keep = {}, []
                for p in cand:
                    k = tuple(p.get("ecr_types") or [])
                    if per.get(k, 0) < 2:
                        keep.append(p)
                        per[k] = per.get(k, 0) + 1
                cand = keep
            for p in cand[:4]:
                front.append(dict(p, score=9.0, gpage=m["_offset"] + p["page"], **meta))
        seen |= {h["gpage"] for h in front}
        if any(h["manual_id"] == m["manual_id"] for h in hits + front):
            for p in pages:
                g = m["_offset"] + p["page"]
                if p.get("setting") and g not in seen:
                    back.append(dict(p, score=0.0, gpage=g, **meta))
                    seen.add(g)
    if front:   # 같은 프로토콜 문서의 '다른 번호' 쪽·중복은 빼고, 넣은 만큼 하위 결과를 덜어냄
        fg = {h["gpage"] for h in front}
        hits = [h for h in hits if h["gpage"] not in fg and (h.get("doc_type") != "protocol" or not h.get("ecr_types"))]
        hits = hits[:max(2, TOP_K - len(front))]
    return front + hits + back


_CODE_TOKEN = re.compile(r"(?i)\b(?:m|menu|p|key)?\s*-?\s*\d{1,4}\b")


_EXAMPLE_Q = re.compile(r"(?i)(예시|예제|샘플|견본|example|sample)")
_LABEL_Q = re.compile(r"(?i)(라벨|바코드|label|barcode)")
_LABEL_FIG = re.compile(r"(?i)라벨\s*예제|label\s*(example|sample)|sample\s*label")
_LABEL_FMT = re.compile(r"(?i)라벨\s*포맷|라벨\s*형식|label\s*format")


LABEL_EXAMPLE_MAX = 12          # 라벨 예시 그림은 최대 12장 (16종 표면 앞쪽부터)


def label_example_pages(manuals: list, question: str) -> list:
    """'바코드 예시', '라벨 예제' 같은 질문 → 매뉴얼의 라벨 예제 그림 쪽(예: CL5200N 6.2 고정라벨포맷 예제)
    그 쪽 글에는 '라벨예제 1/2' 밖에 없어 검색에 안 걸리므로 그림 설명으로 찾아 맨 앞에 넣음"""
    if not (_EXAMPLE_Q.search(question or "") and _LABEL_Q.search(question or "")):
        return []
    out = []
    for m in manuals:
        if _mode(m) == "protocol":
            continue
        try:
            figs = load_figures(m["manual_id"])
            pages = load_index(m["manual_id"])[0]
        except Exception:
            continue
        by_no = {str(x["page"]): x for x in pages}
        for pg, fl in sorted(figs.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
            p = by_no.get(str(pg))
            if not p:
                continue
            txt = (p.get("title") or "") + " " + (p.get("text") or "")
            # ① 그림 설명이 '라벨예제' ② '라벨 포맷/Label Format' 쪽에 mm 크기와 그림이 4개 이상 (예: CL7200 6.5 라벨 포맷 표)
            if (any(_LABEL_FIG.search(f.get("context") or "") for f in fl)
                    or (_LABEL_FMT.search(txt) and re.search(r"\d\s*mm", txt) and len(fl) >= 4)):
                out.append(dict(p, score=9.0, manual_id=m["manual_id"], manual_name=m["manual_name"],
                                doc_type=_mode(m), gpage=m["_offset"] + p["page"], label_example=True))
        if out:
            break                  # 첫 번째(기본) 매뉴얼의 예제만
    return out[:3]


_SPEC_Q = re.compile(r"(?i)사양|규격|스펙|\bspecs?\b|specification|\bcapa(city)?\b|최대\s*용량|최대\s*하중")
_SPEC_T = re.compile(r"(?i)규격|사양|specification")
_SPEC_V = re.compile(r"(?i)최대\s*용량|capacity|\bmax\b|최대\s*중량|division|구간|e\s*=|d\s*=")
_SECTION = re.compile(r"^\s*\d+(\s*\.\s*\d+)+")


def spec_pages(manuals: list, question: str) -> list:
    """'저울 사양', 'CL5200 스펙', 'capacity' 같은 질문 → 매뉴얼의 제품 규격 쪽(최대용량·구간 등 표)
    '사양'이 '저울 설정 메뉴'로 엉뚱하게 잡히던 문제 (예: CL5200N 국문 2.2 규격 14~15쪽)"""
    if not _SPEC_Q.search(question or ""):
        return []
    out = []
    for m in manuals:
        if _mode(m) == "protocol":
            continue
        try:
            pages = load_index(m["manual_id"])[0]
        except Exception:
            continue
        for i, p in enumerate(pages):
            if p.get("is_toc") or not _SPEC_T.search(p.get("title") or "") or not _SPEC_V.search(p.get("text") or ""):
                continue
            pick = [p]
            nxt = pages[i + 1] if i + 1 < len(pages) else None
            if nxt and not _SECTION.match(nxt.get("title") or "") and re.search(
                    r"(?i)동작\s*온도|전원|power|temperature|range", (nxt.get("text") or "")[:600]):
                pick.append(nxt)          # 규격 표가 다음 쪽까지 이어지면 같이 (동작온도·전원 등)
            for q in pick:
                out.append(dict(q, score=9.0, manual_id=m["manual_id"], manual_name=m["manual_name"],
                                doc_type=_mode(m), gpage=m["_offset"] + q["page"], spec_page=True))
            break
        if out:
            break                  # 첫 번째(기본) 매뉴얼의 규격만
    return out[:2]


_ERR_PHRASE = re.compile(r"\b[A-Z][A-Z/]{1,}(?:\s+[A-Z][A-Z/]{1,}){1,5}(?:\s*\d{1,3})?\b")


def error_guide_pages(extra_manuals: list, text: str) -> list:
    """에러 문구(예: 'ADM NOT IN CODE 03')가 권한 문서(트러블슈팅 가이드 등)의 쪽에 그대로 있으면 그 쪽을 꼭 포함
    → 일반 에러 설명 문서만 보고 '초기화 필요'로 끝나지 않고, 조치 절차(CAL 8183 A/D 초기화 등)까지 안내"""
    phrases = []
    for m in _ERR_PHRASE.finditer((text or "").upper()):
        ph = re.sub(r"\s+", " ", m.group(0)).strip()
        if len(ph) >= 6 and ph not in phrases:
            phrases.append(ph)
    if not phrases:
        return []
    out = []
    for m in extra_manuals:
        if _mode(m) == "protocol":
            continue
        try:
            pages = load_index(m["manual_id"])[0]
        except Exception:
            continue
        cands = []
        for p in pages:
            if p.get("is_toc"):
                continue
            body = re.sub(r"\s+", " ", ((p.get("title") or "") + " " + (p.get("text") or "")).upper())
            body_nospace = body.replace(" ", "")
            sc = 0
            for ph in phrases:
                core = re.sub(r"\s*\d+$", "", ph)          # 'ADM NOT IN CODE 03' → 'ADM NOT IN CODE'
                if ph.replace(" ", "") in body_nospace:
                    sc = max(sc, 10)
                elif core.replace(" ", "") in body_nospace:
                    sc = max(sc, 5)
            if not sc:
                continue
            # 조치 절차가 있는 쪽 우대 (에러 목록·목차 쪽보다): CAL·MENU·STEP·PRESS·초기화·8xxx 메뉴 번호
            sc += min(4, len(re.findall(r"\bCAL\b|\bMENU\b|\bSTEP\b|\bPRESS\b|초기화|\b8\d{3}\b", body)))
            cands.append((sc, p))
        cands.sort(key=lambda x: -x[0])
        for sc, p in cands[:2]:
            out.append(dict(p, score=8.0, manual_id=m["manual_id"], manual_name=m["manual_name"],
                            doc_type=_mode(m), gpage=m["_offset"] + p["page"], err_guide=True))
    return out[:3]


def is_korean(text: str) -> bool:
    """답변 언어: 한글이 있으면 한국어. 번호만 쓴 질문(P526, M1873)도 한국어.
    번호를 뺀 나머지에 영어 단어가 있을 때만 영어 (예: 'How do I change the date format?')"""
    t = text or ""
    if re.search(r"[가-힣]", t):
        return True
    return not re.search(r"[A-Za-z]{2,}", _CODE_TOKEN.sub(" ", t))


def _ask(code_lbl: str, name: str, question: str) -> str:
    return f"{code_lbl} {name} 설정 방법" if is_korean(question) else f"How to use {code_lbl} {name}"


def related_items(question, ctx, hits, role, manuals, used_pages=()):
    """'혹시 이걸 찾으셨나요?' 버튼 (최대 3개): 답변에 쓰지 않은, 질문과 이름이 겹치는 다른 항목
    → 누르면 question 문장이 그대로 전송됨. 디파인·권한 밖 항목은 넣지 않음"""
    used = {(h.get("notion") or {}).get("code") for h in hits if h["gpage"] in used_pages} - {None}
    out, seen = [], set(used)
    words = {w for w in re.findall(r"[가-힣A-Za-z]{2,}", question.replace("메세지", "메시지"))
             if w not in ("설정", "방법", "알려줘", "알려주세요", "어떻게", "있어", "하는", "how", "to", "the")}
    for i, e, sc, rel in ctx.get("notion_related") or []:
        code = e.get("code") or ""
        name = e.get("title_ko") or e.get("title") or ""
        forced = code.upper() in (ctx.get("notion_related_forced") or set())
        if code in seen or not (forced or any(w.lower() in name.lower() for w in words)):
            continue
        seen.add(code)
        lbl = notion_kb.code_label(e)
        out.append({"label": f"{lbl} {name}".strip(), "question": _ask(lbl, name, question)})
    want = [c for c in glossary.related_codes(question, _PRODUCT.get()) if c not in seen]
    for m in manuals[:1]:                 # 용어 사전 '관련 ####' 인데 노션에 없는 메뉴 → 사용자 매뉴얼 목차 이름으로
        toc_all = {}
        for t in toc_entries(m["manual_id"]):
            toc_all.setdefault("M" + t["code"], []).append(t)
        tg = [t["page"] for c in glossary.target_codes(question, _PRODUCT.get()) for t in toc_all.get(c, [])]
        # 목차에 같은 번호가 둘 이상이면(목차 읽기 오류) 본 항목 쪽과 가까운 것
        toc = {c: min(v, key=lambda t: abs(t["page"] - tg[0]) if tg else 0) for c, v in toc_all.items()}
        for c in want:
            if c in toc and c not in seen and len(out) < 3:
                seen.add(c)
                out.append({"label": f"{c} {toc[c]['name']}", "question": _ask(c, toc[c]["name"], question)})
    for m in manuals:                     # 사용자 매뉴얼 목차에서 이름이 겹치는 메뉴
        if len(out) >= 3:
            break
        for t in toc_entries(m["manual_id"]):
            code = "M" + t["code"]
            if code in seen or not any(w in t["name"] for w in words):
                continue
            if any(h["manual_id"] == m["manual_id"] and h["page"] == t["page"] and h["gpage"] in used_pages for h in hits):
                continue
            seen.add(code)
            out.append({"label": f"{code} {t['name']}", "question": _ask(code, t["name"], question)})
            if len(out) >= 3:
                break
    return out[:3]


def ambiguous_catalog(ctx, question, role):
    """한 번호에 세부 항목이 여럿이면 답변 아래 '어떤 기능인가요?' 목록 (누르면 그 항목 질문)"""
    amb = ctx.get("ambiguous")
    if not amb:
        return None
    import catalog
    ko = is_korean(question)
    items = []
    for j, (i, e, k) in enumerate(amb):
        lbl = notion_kb.code_label(e)
        name = e.get("title_ko") or e.get("title") or ""
        items.append({"id": f"a{j}", "parent": "", "kind": e["kind"], "code": lbl, "name": name, "name2": "",
                      "group": "", "badge": "펌웨어 추가" if e.get("is_define") else "", "leaf": True, "count": 0,
                      "question": _ask(lbl, name, question)})
    lbl = notion_kb.code_label(amb[0][1])
    title = (f"{lbl} 안에 세부 기능이 {len(items)}개 있어요. 어떤 기능인가요?" if ko
             else f"{lbl} has {len(items)} settings. Which one do you mean?")
    return {"kind": amb[0][1]["kind"], "title": title, "columns": catalog.COLUMNS["ko" if ko else "en"], "items": items}


def answer(question: str, product: str, model: str = "", country: str = "",
           firmware: str = "", revision: str = "", role: str = "User", images: list = None) -> dict:
    t0 = time.time()
    role = normalize_role(role)
    asked_text = bool((question or "").strip())        # 질문 글을 썼는지 (사진만 보낸 경우와 구분)
    question = (question or "").strip() or "첨부한 사진의 문제를 확인해 주세요"
    # 모델을 고르지 않은 문의(R&D): 질문에 적힌 제품·모델명으로 찾음. 못 찾으면 볼 수 있는 문서 전체에서 검색
    detected = None
    if not (model or "").strip():
        import products as P
        dp, dm = P.detect(question)
        if dp or dm:
            detected = {"product": dp, "model": dm}
            product, model = dp or product, dm
        elif not (product or "").strip() or role == "rnd":
            product = ""
    ai = ai_predict(question)              # ⓪ 이관 AI(e5+로지스틱 회귀): 유형·긴급도·이관·담당 팀
    intent = ({k: ai[k] for k in ("category", "category_conf", "urgency")} if ai
              else classify(question))     #    (학습 전이면 나이브 베이즈 분류 모델)
    ctx = dict(product=product, model=model, country=country, firmware=firmware,
               revision=revision, role=role, **intent)
    ctx["unknown_key"] = unknown_function_key(question)   # 이름을 댄 기능키가 매뉴얼에 없으면 결론 고정
    base = {"role": ROLE_LABEL[role], **intent, "detected": detected}

    import products as _P
    _PRODUCT.set(_P.detect(question)[0] or product or "")   # 용어 사전: 질문에 적힌 제품 > 고른 제품
    manuals = select_manuals(product, country, model, role)
    # 같은 제품·지역 문서 중 '권한이 더 높아야 볼 수 있는' 문서 (내용은 보여주지 않고, 있다는 사실만 안내 → 기술문의)
    visible_ids = {m["manual_id"] for m in manuals}
    restricted = [] if role == "rnd" else [m for m in select_manuals(product, country, model, "rnd")
                                           if m["manual_id"] not in visible_ids]
    notion = notion_pools(product, model, country, role)
    has_notion = any(notion[k] for k in ("normal", "define", "restricted"))

    # '메뉴 뭐 있어?' 같은 목록 질문 → AI 없이 목록 카드 (모델·국가·권한에 맞는 항목만)
    import catalog
    want = catalog.detect(question)
    if want:
        ko = {}
        for m in select_manuals(product, "South Korea", model, role):
            if _mode(m) != "protocol":
                for c, n in toc_names(m["manual_id"]).items():
                    ko.setdefault(c, n)
        cat = catalog.build(want[0], want[1], question, product, model, country, role,
                            [dict(m, doc_type=_mode(m)) for m in manuals], notion, toc_names, ko)
        if cat:
            srcs = [{"page": 0, "gpage": 0, "code": None, "printed_page": "목차", "title": "목차",
                     "manual_id": m["manual_id"], "manual": m["manual_name"], "score": 0, "snippet": ""}
                    for m in manuals if want[0] in ("menu", "all") and _mode(m) != "protocol"
                    and toc_names(m["manual_id"])][:1]
            kinds = {"param": "파라미터 매뉴얼", "key": "기능키 매뉴얼"}
            srcs += [{"page": 0, "gpage": 0, "code": None, "printed_page": "", "title": v, "manual_id": notion_kb.MANUAL_ID,
                      "manual": v, "score": 0, "snippet": ""} for k, v in kinds.items() if want[0] in (k, "all")]
            return {
                **base,
                "answer": cat["title"], "catalog": cat,
                "found": True, "escalate": False, "escalate_reason": "",
                **route(intent, True, False, "", ai=ai),
                "manual": " / ".join(s_["manual"] for s_ in srcs), "manual_id": None,
                "documents": [m["manual_name"] for m in manuals], "figures": [], "sources": srcs,
                "prerequisites": [], "related": [], "elapsed_ms": int((time.time() - t0) * 1000),
            }
    # 권한 밖 문서는 '질문과 정말 관련 있을 때만' 있다고 안내 (문서가 있다는 것만으로는 안내하지 않음)
    r_rel = relevance(restricted, question) if restricted else (0.0, 0.0)
    v_rel = relevance(manuals, question) if (restricted and manuals) else (0.0, 0.0)
    restricted_hit = is_relevant(r_rel) and (r_rel[0] > v_rel[0] + 0.1 or r_rel[1] > v_rel[1] + 0.03)
    if not manuals and restricted_hit and not has_notion:
        reason = "상위 권한 전용 문서에만 있는 내용"
        return {
            **base,
            "answer": RESTRICTED_MSG,
            "found": False, "escalate": True, "escalate_reason": reason,
            **route(intent, False, True, reason, ai=ai),
            "manual": None, "manual_id": None, "documents": [], "figures": [], "sources": [],
            "restricted": True, "elapsed_ms": int((time.time() - t0) * 1000),
        }
    if not manuals and not has_notion:
        # 볼 수 있는 문서가 없는 조합 → Gemini 호출 없이 바로 기술문의 접수 안내
        import lists
        region = next((r["name"] for r in lists.load()["regions"] if r["id"] == country_to_region(country)), "")
        what = " ".join(x for x in (product, model) if x) or "선택한 제품"
        msg = (f"현재 **{what}{' / ' + region if (country or '').strip() else ''}** 문서가 등록되어 있지 않아 자동 안내가 어렵습니다.\n"
               f"기술문의를 접수해 주시면 담당자가 확인 후 답변드리겠습니다.")
        return {
            **base,
            "answer": msg,
            "found": False, "escalate": True, "escalate_reason": "해당 모델/지역의 매뉴얼 미등록",
            **route(intent, False, True, "해당 모델/지역의 매뉴얼 미등록", ai=ai),
            "manual": None, "manual_id": None, "documents": [], "figures": [], "sources": [],
            "elapsed_ms": int((time.time() - t0) * 1000),
        }

    primary = manuals[0] if manuals else {"manual_id": None, "manual_name": "기능 매뉴얼(노션)"}
    photos = analyze_photos(images, manuals)            # 사진 → 종류·글자·같은 장면 (이미지 AI)
    # 질문 글이 있으면: 사진에서 확실한 것(매뉴얼 화면 문구·같은 장면)이 있을 때만 검색에 섞음 (질문과 다른 사진이 검색을 흐리지 않게)
    photo_hint = " ".join(p["search_hint"] for p in photos if not asked_text or p.get("specific"))
    rewritten = rewrite_query((question + " " + photo_hint).strip(), primary["manual_id"],
                              [m["manual_name"] for m in manuals[1:]]) if manuals else ""
    q_all = (question + " " + photo_hint + " " + rewritten).strip()
    if role == "user":
        hits = search_manuals(manuals, q_all)
    else:
        # Partner·R&D: User가 보는 문서 검색 결과를 먼저 (User 답변은 그대로 받고), 권한 문서는 그 뒤에 더함
        base_ids = {m["manual_id"] for m in select_manuals(product, country, model, "user")}
        base_m = [m for m in manuals if m["manual_id"] in base_ids]
        extra_m = [m for m in manuals if m["manual_id"] not in base_ids]
        hits = search_manuals(base_m, q_all) if base_m else []
        extra = search_manuals(extra_m, q_all, top_k=2) if extra_m else []
        top = hits[0]["score"] if hits else 0
        hits = hits + [h for h in extra if not hits or h["score"] >= 0.5 * top]   # 꽤 관련 있는 것만
        # 에러 문구가 권한 문서(트러블슈팅 가이드)에 그대로 있으면 그 쪽을 두 번째에 꼭 넣음
        err_txt = question + " " + " ".join(" ".join(p.get("display_msgs") or []) for p in photos)
        eg = error_guide_pages(extra_m, err_txt) if extra_m else []
        if eg:
            have = {h["gpage"] for h in eg}
            rest = [h for h in hits if h["gpage"] not in have]
            hits = rest[:1] + eg + rest[1:]

    # 사진과 '같은 장면'인 매뉴얼 페이지는 검색 결과에 꼭 포함
    seen = {h["gpage"] for h in hits}
    mid_info = {m["manual_id"]: m for m in manuals}
    for p in photos:
        for mt in p["matches"]:
            if mt["same_scene"] and mt["gpage"] not in seen:
                page = load_index(mt["manual_id"])[0][mt["page"] - 1]
                hits.insert(0, dict(page, score=mt["score"], manual_id=mt["manual_id"],
                                    manual_name=mid_info[mt["manual_id"]]["manual_name"],
                                    doc_type=_mode(mid_info[mt["manual_id"]]), gpage=mt["gpage"]))
                seen.add(mt["gpage"])
    hits = boost_title_docs(hits, manuals, q_all, question)
    hits = front_target_pages(hits, manuals, question, ctx)
    hits = front_display_pages(hits, manuals, photos)[:TOP_K + 2]
    hits = add_short_doc_pages(hits, manuals)
    hits = add_protocol_pages(hits, manuals, question)
    ctx["restricted"] = ""
    hits = add_notion_hits(hits, notion, question, glossary.expand((question + " " + rewritten).strip(), _PRODUCT.get()), role, ctx)
    hits = keep_target_first(hits, ctx)
    spec = spec_pages(manuals, question)
    if spec:                   # 제품 사양·규격 질문: 매뉴얼 규격 쪽을 맨 앞에
        sg = {h["gpage"] for h in spec}
        # 사양 질문엔 기능 매뉴얼(노션) 항목을 섞지 않음 ('spec' 에 바코드 파라미터 P692 가 끼어 답이 흐려지던 문제)
        hits = spec + [h for h in hits if h["gpage"] not in sg and h.get("doc_type") != "notion"]
        ctx.pop("notion_main", None)
    label_ex = label_example_pages(manuals, question)
    if label_ex:               # 라벨·바코드 예시 질문: 매뉴얼 라벨 예제 쪽을 맨 앞에 (같은 쪽 중복 제거)
        lg = {h["gpage"] for h in label_ex}
        hits = label_ex + [h for h in hits if h["gpage"] not in lg]
    if restricted_hit and not ctx.get("restricted") and not ctx.get("notion_main"):   # '있다'는 사실만 Gemini 에 알림
        ctx["restricted"] = "있음 (상위 권한 전용 문서에서 질문과 관련된 내용이 검색됨)"
    ctx["photos"] = photo_note(photos)
    if ctx.get("ambiguous") and not any(h.get("doc_type") == "notion" for h in hits):
        # 번호만 물었고 그 번호에 세부 기능이 여럿 → AI 로 아무거나 답하지 않고 '어떤 기능인가요?' 목록
        cat = ambiguous_catalog(ctx, question, role)
        return {
            **base,
            "answer": cat["title"], "catalog": cat,
            "found": True, "escalate": False, "escalate_reason": "",
            **route(intent, True, False, "", ai=ai),
            "manual": None, "manual_id": None, "documents": [m["manual_name"] for m in manuals],
            "figures": [], "sources": [], "prerequisites": [], "related": [],
            "elapsed_ms": int((time.time() - t0) * 1000),
        }
    if ctx.get("restricted_named") or ctx.get("other_model_named"):
        e = ctx.get("restricted_named") or ctx["other_model_named"]
        name = f"{notion_kb.full_label(e)} {e.get('title', '')}".strip()
        if ctx.get("restricted_named"):
            msg, reason, esc = RESTRICTED_MSG, "상위 권한 전용 기능", True
        else:
            ms = ", ".join(m for m in e.get("models") or [] if m)
            msg = (f"문의하신 {name} 기능은 {ms} 모델용 기능이라 {model or '선택한 모델'}에는 해당하지 않습니다.\n"
                   f"다른 모델에서 같은 기능이 필요하시면 기술문의를 접수해 주세요." if is_korean(question) else
                   f"{name} is a feature for {ms} models and does not apply to {model or 'the selected model'}.\n"
                   f"If you need it on another model, please submit a technical inquiry.")
            reason, esc = "", False
        return {
            **base,
            "answer": msg, "found": not esc, "escalate": esc, "escalate_reason": reason,
            **route(intent, not esc, esc, reason, ai=ai),
            "manual": None, "manual_id": None, "documents": [m["manual_name"] for m in manuals],
            "figures": [], "sources": [], "prerequisites": [], "related": related_items(question, ctx, [], role, manuals),
            "elapsed_ms": int((time.time() - t0) * 1000),
        }
    result, used_model = generate_answer(question, ctx, hits)
    if not result.found and notion.get("other_region"):
        # 이 나라 사양 문서에는 없고, 다른 지역 사양(해외/국내) 전용 기능 항목에 확실히 맞으면 '못 찾음' 대신 '사양 미지원'
        q_terms = glossary.expand(question, _PRODUCT.get(), count=False)
        cand = [x for x in notion_kb.search(glossary.expand((question + " " + rewritten).strip(), _PRODUCT.get()),
                                            question, notion["other_region"], 1, keyword_score, embed_query, q_terms) if x[3]]
        if cand and not _has_topic_word(question, cand[0][1]):
            cand = []          # 질문의 핵심 낱말(예: '세금')이 그 항목에 실제로 없으면 안내하지 않음 ('여권 설정' 오탐 방지)
        if cand:
            kr = country_to_region(country) == "KR"
            msg = (f"문의하신 기능은 {'국내' if kr else '해외'} 사양에서는 지원되지 않습니다." if is_korean(question) else
                   f"This feature is not supported in the {'Korean domestic' if kr else 'overseas'} specification.")
            return {
                **base,
                "summary": msg, "answer": msg, "found": True, "escalate": False, "escalate_reason": "",
                **route(intent, True, False, "", ai=ai),
                "manual": None, "manual_id": None, "documents": [m["manual_name"] for m in manuals],
                "figures": [], "sources": [], "prerequisites": [], "related": [],
                "search_query": rewritten, "elapsed_ms": int((time.time() - t0) * 1000),
            }

    # 줄바꿈 정리: 그림 표시는 단독 줄로, 번호 단계(1. 2. ...)는 새 줄에서 시작
    answer_text = normalize_layout(result.answer)
    if not images:   # 사진이 없는데 '올려주신 사진/내용은 …'으로 시작하면 그 줄 삭제
        answer_text = re.sub(r"^올려주신\s*(사진|내용|이미지)[^\n]*\n+", "", answer_text)

    # 검색된 페이지의 그림만 후보 (전역 ID = 문서페이지-번호)
    fig_map = {}
    for h in hits:
        if h.get("doc_type") == "notion":
            for im in h["notion"].get("images", []):
                if im.get("saved"):
                    gid = f"{h['gpage']}-{im['n']}"
                    fig_map[gid] = {"id": gid, "page": h["gpage"], "manual_id": h["manual_id"],
                                    "local_id": f"{h['notion']['id']}_{im['n']}",
                                    "context": im.get("context") or im.get("caption") or "", "full": False,
                                    "caption": im.get("caption", "")}
            continue
        for f in load_figures(h["manual_id"]).get(str(h["page"]), []):
            gid = f"{h['gpage']}-{f['id'].split('-')[1]}"
            fig_map[gid] = {"id": gid, "page": h["gpage"], "manual_id": h["manual_id"],
                            "local_id": f["id"], "context": f["context"], "full": bool(f.get("full"))}

    answer_text, _dropped = drop_mismatched_figures(answer_text, fig_map)
    figures_used = []
    for fid in FIG_MARK.findall(answer_text):
        if fid in fig_map and fid not in figures_used:
            figures_used.append(fid)
        elif fid not in fig_map:
            answer_text = answer_text.replace("{{그림:%s}}" % fid, "")   # 없는 그림 ID 제거

    # 답을 못 찾았으면(found=false) 검색만 한 쪽을 '근거'로 보여주지 않음 (근거가 있는데 왜 접수냐는 혼동 방지)
    gp = {h["gpage"] for h in hits}
    used_pages = {n for n in result.used_pages if n in gp}
    for n in set(result.used_pages) - gp:        # AI 가 문서 페이지 대신 PDF·인쇄 쪽 번호를 적은 경우 → 맞는 발췌로
        m = next((h for h in hits if h.get("doc_type") != "notion" and str(n) in (str(h["page"]), str(h.get("printed_page") or ""))), None)
        if m:
            used_pages.add(m["gpage"])
    if used_pages:     # 근거로 쓴 문서가 아닌 다른 문서의 그림은 뺌 (기능키 답에 USB 업데이트 가이드 저울 사진이 붙던 문제)
        used_docs = {h["manual_id"] for h in hits if h["gpage"] in used_pages}
        for fid in list(figures_used):
            if fig_map[fid]["manual_id"] not in used_docs:
                figures_used.remove(fid)
                answer_text = answer_text.replace("{{그림:%s}}" % fid, "")
    if not used_pages and result.found:
        used_pages = {h["gpage"] for h in hits}
    if result.found:   # 단계에 그림이 빠졌으면 근거 페이지 그림 중 맞는 것을 자동 삽입
        answer_text, figures_used = attach_step_figures(
            answer_text, figures_used, [v for v in fig_map.values() if v["page"] in used_pages and not v["full"]])
        answer_text, figures_used = add_notion_examples(answer_text, figures_used, hits, used_pages, fig_map,
                                                        is_korean(question))
        # 라벨·바코드 예시 질문인데 매뉴얼 라벨 예제 그림이 빠졌으면 끝에 붙임
        lab = [v for v in fig_map.values() if v["page"] in {h["gpage"] for h in label_ex}
               and not v["full"] and v["id"] not in figures_used][:LABEL_EXAMPLE_MAX]
        if lab:
            answer_text += ("\n\n라벨 예시 (매뉴얼 '고정라벨포맷 예제')" if is_korean(question)
                            else "\n\nLabel examples (manual: fixed label format examples)")
            for v in lab:
                answer_text += "\n{{그림:%s}}" % v["id"]
                figures_used.append(v["id"])
            used_pages |= {v["page"] for v in lab}
        # 프로토콜·슬라이드: 근거 쪽 전체 그림이 빠졌으면 끝에 붙임 (설정 방법 쪽 제외, 최대 2장)
        setting = {h["gpage"] for h in hits if h.get("setting")}
        for v in fig_map.values():
            if (v["full"] and v["page"] in used_pages and v["page"] not in setting and v["id"] not in figures_used
                    and sum(fig_map[f]["full"] for f in figures_used) < 2):
                answer_text += "\n{{그림:%s}}" % v["id"]
                figures_used.append(v["id"])

    answer_text = re.sub(r"\n[ \t]*\n[ \t]*\n+", "\n\n", answer_text).strip()
    # AI 가 쓴 '먼저 ○○ 설정이 필요합니다' 문장은 지움 (서버가 접힘 칸 기준으로 정확히 다시 붙임)
    answer_text = re.sub(r"^.*먼저\s*(MENU\s*)?[MPK]?\d{3,4}[^\n]*?설정이\s*필요합니다.*$\n?", "", answer_text, flags=re.M).strip()
    if role != "rnd":   # 디파인 이름·문구는 R&D 에게만
        answer_text = re.sub(r"[^\n.]*특정 디파인\([^)]*\)[^\n.]*\.?\s*", "", answer_text).strip()
    answer_text = answer_text.replace("(노션)", "").replace("노션", "기능 매뉴얼")
    # 서버 안의 기능키 표시(K129)가 답변에 섞이면 사람이 읽는 이름으로 (기능키 129번 / Function Key 129)
    ko_ans = is_korean(question)
    answer_text = re.sub(r"(기능키\s*)?(?<![A-Za-z0-9])K(\d{1,3})(?![0-9])(\s*번)?",
                         lambda m: f"기능키 {m.group(2)}번" if ko_ans else f"Function Key {m.group(2)}", answer_text)
    answer_text = re.sub(r"(?i)function\s*key\s*(Function Key \d+)", r"\1", answer_text)
    main_n = next((h["notion"] for h in hits if h.get("doc_type") == "notion" and h["gpage"] in used_pages), None)
    answer_text = tidy_sections(answer_text, bool(main_n and main_n.get("kind") in ("param", "key")), ko_ans)
    # 맨 위 '결론' 한 문장 (본문과 같은 정리: 노션 말·디파인 이름·K코드)
    summary = (getattr(result, "summary", "") or "").strip().replace("노션", "기능 매뉴얼")
    uk = ctx.get("unknown_key")
    if uk and any(uk in (h.get("text") or "") for h in hits if h["gpage"] in used_pages):
        uk = ""                                   # 사용자 매뉴얼 등 근거 쪽에 그 이름이 나오면 AI 답을 그대로 둠
    if uk:                                         # 매뉴얼에 없는 기능키: 결론은 서버가 고정 (번호 추측·엉뚱한 확인 방지)
        k = uk
        summary = (f"{k} 기능키는 아직 기능 매뉴얼에 없습니다. 기능키를 키에 할당하는 방법(MENU 1881)만 안내드려요."
                   if ko_ans else f"The '{k}' function key is not in the function manual yet. Only how to assign a function key (MENU 1881) is shown below.")
    summary = re.sub(r"(기능키\s*)?(?<![A-Za-z0-9])K(\d{1,3})(?![0-9])(\s*번)?",
                     lambda m: f"기능키 {m.group(2)}번" if ko_ans else f"Function Key {m.group(2)}", summary)
    if role != "rnd":
        summary = DEFINE_NAME.sub("", summary).strip()
    if summary and answer_text.startswith(summary):
        answer_text = answer_text[len(summary):].lstrip()
    vt = None
    vt_page = ctx.get("value_table_for")
    if result.found and vt_page and vt_page in used_pages:
        h0 = next((h for h in hits if h["gpage"] == vt_page), None)
        vt = value_table(h0["notion"], ko_ans) if h0 else None
    board_user = role == "user" and any(p["type"] == "board" for p in photos)

    prerequisites = notion_prereqs([h for h in hits if h.get("doc_type") == "notion" and h["gpage"] in used_pages],
                                   notion, role, manuals)
    # '먼저 필요한 설정'은 화면 맨 위 접힘 칸으로 보여 주므로 본문에 안내 문장을 따로 붙이지 않음
    used_define = role != "rnd" and result.found and any(
        h.get("doc_type") == "notion" and h["gpage"] in used_pages and h["notion"].get("is_define") for h in hits)
    if role != "rnd":
        answer_text = DEFINE_NAME.sub("", answer_text)
        answer_text = re.sub(r"\.\s*\.", ".", re.sub(r"[ \t]+\.", ".", answer_text))
    if used_define:   # 일부 펌웨어 전용 기능 → 내용은 안내하고, 펌웨어 적용 여부 확인을 위해 기술문의로 이관
        answer_text = answer_text.rstrip() + "\n\n" + (DEFINE_NOTICE if is_korean(question) else DEFINE_NOTICE_EN)
        result.escalate = True
        result.escalate_reason = result.escalate_reason or DEFINE_REASON
    sources = [
        {"page": h["page"], "gpage": h["gpage"], "code": (h.get("notion") or {}).get("code"),
         # 인쇄 쪽 번호를 못 읽은 문서(프로토콜·슬라이드)는 PDF 쪽 번호 / 기능 매뉴얼은 항목 번호(M1872, P535, 22번)
         "printed_page": notion_kb.code_label(h["notion"]) if h.get("notion") else (h["printed_page"] or h["page"]),
         "title": h["title"],
         "manual_id": h["manual_id"],
         "manual": notion_kb.source_name(h["notion"]) if h.get("notion") else h["manual_name"],
         "score": h["score"], "snippet": h["text"][:200]}
        for h in hits if h["gpage"] in used_pages
    ] if result.found else []
    if not ko_ans:      # 영어 질문: 노션 원문으로 서버가 붙인 글도 영어로 (사진은 그대로)
        answer_text, vt, prerequisites = english_notion_parts(answer_text, vt, prerequisites)
    return {
        **base,
        "summary": summary,
        "value_table": vt,
        "answer": answer_text,
        "figures": [fig_map[fid] for fid in figures_used],
        "prerequisites": prerequisites,
        "found": result.found,
        "escalate": result.escalate,
        "escalate_reason": result.escalate_reason,
        **route(intent, result.found, result.escalate or board_user,
                result.escalate_reason or ("메인보드·내부 사진: 기술자 점검 필요" if board_user else ""), ai=ai),
        "photo_analysis": [{**{k: p[k] for k in ("type", "name", "conf", "text", "matches")},
                            "display_msgs": p.get("display_msgs", []), "photo_model": p.get("photo_model", ""),
                            "photo_fw": p.get("photo_fw", "")} for p in photos],
        "manual": " / ".join(dict.fromkeys(s["manual"] for s in sources)) or primary["manual_name"],
        "manual_id": primary["manual_id"] or notion_kb.MANUAL_ID,
        "documents": [m["manual_name"] for m in manuals],
        "sources": sources,
        "related": related_items(question, ctx, hits, role, manuals, used_pages),
        "catalog": ambiguous_catalog(ctx, question, role),
        "retrieved_pages": [h["gpage"] for h in hits],
        "model_used": used_model,
        "search_query": rewritten,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }
