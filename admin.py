"""
내부 문서 관리 (관리자 전용, GitHub 에 올리지 않는 문서)
- 브라우저: {서버주소}/admin  → 관리자 비밀번호(ADMIN_TOKEN) + PDF + 공개 범위 입력 → 업로드
- 서버가 직접 변환: 글 검색용(임베딩) + 그림 찾기 + 그림 벡터(CLIP) → PRIVATE_DIR(Railway Volume)에 저장
"""
import csv
import json
import os
import re
import shutil
import threading
import time

import numpy as np
from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pathlib import Path
from pydantic import BaseModel

import lists
import storage

router = APIRouter()


def now_kst() -> str:
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")
STATUS = {}            # manual_id → 진행 상태 문구
_build_lock = threading.Lock()


def _check(token):
    real = os.getenv("ADMIN_TOKEN", "")
    if not real or not storage.PRIVATE_DIR:
        raise HTTPException(503, "서버에 ADMIN_TOKEN / PRIVATE_DIR 설정이 없습니다.")
    if not token or not __import__("hmac").compare_digest(token, real):
        raise HTTPException(401, "관리자 비밀번호가 틀렸습니다.")


def _write_catalog(rows):
    path = storage.private_catalog()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=storage.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in storage.FIELDS})


def _private_rows():
    return [r for r in storage.catalog_rows() if r["_private"]]


def _clear_caches(manual_id):
    import figures
    import rag
    rag._index_cache.pop(manual_id, None)
    rag._toc_cache.pop(manual_id, None)
    figures._cache.pop(manual_id, None)
    try:
        import image_ai
        image_ai.reload_index()
    except Exception:
        pass


def _update_image_vectors(manual_id, remove_only=False):
    import image_ai
    from figures import figure_image, load_figures
    from PIL import Image
    path = image_ai.private_vec_path()
    vecs, meta = image_ai._load_npz(path)
    keep = [i for i, m in enumerate(meta) if m["manual_id"] != manual_id]
    vecs, meta = [vecs[i] for i in keep], [meta[i] for i in keep]
    if not remove_only:
        items = [f for page in load_figures(manual_id).values() for f in page]
        for n, f in enumerate(items, 1):
            STATUS[manual_id] = f"그림 벡터 변환 {n}/{len(items)}"
            try:
                vecs.append(image_ai.embed_image(Image.open(figure_image(manual_id, f["id"]))))
                meta.append({"manual_id": manual_id, "fig_id": f["id"],
                             "page": int(f["id"].split("-")[0]), "context": f["context"][:120]})
            except Exception as e:
                print(f"⚠ 그림 벡터 실패 {f['id']}: {e}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vectors=np.array(vecs, dtype=np.float16).reshape(len(vecs), -1),
                        meta=np.array(json.dumps(meta, ensure_ascii=False)))


def _build(manual_id):
    from figures import build_figures
    from step2_build_index import embed_texts, extract_pages
    from protocol import enrich_pages
    with _build_lock:
        try:
            idx = storage.PRIVATE_DIR / "index"
            idx.mkdir(parents=True, exist_ok=True)
            for old in idx.glob(f"{manual_id}*"):            # 다시 올린 경우 이전 변환본 삭제
                old.unlink()
            shutil.rmtree(storage.figure_dir(manual_id), ignore_errors=True)
            shutil.rmtree(storage.page_dir(manual_id), ignore_errors=True)

            STATUS[manual_id] = "글 추출 중"
            pages = extract_pages(storage.pdf_path(manual_id))
            if lists.doc_mode(storage.doc_type(manual_id)) == "protocol":   # 타입 번호·시리얼 설정·설정 방법 머리말
                STATUS[manual_id] = "프로토콜 타입·시리얼 설정 읽는 중"
                pages = enrich_pages(pages, storage.pdf_path(manual_id))
            (idx / f"{manual_id}.json").write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
            STATUS[manual_id] = f"글 검색용 변환 중 ({len(pages)}쪽)"
            try:
                vecs = embed_texts([p["text"] for p in pages], os.getenv("EMBED_MODEL", "gemini-embedding-2"))
                np.save(idx / f"{manual_id}.npy", vecs)
            except Exception as e:
                print(f"⚠ 임베딩 실패 → 키워드 검색만 사용: {e}")
            STATUS[manual_id] = "그림 위치 찾는 중"
            build_figures(manual_id)
            _clear_caches(manual_id)
            if lists.doc_mode(storage.doc_type(manual_id)) != "protocol":   # 프로토콜 도식은 사진 비교 대상 아님
                _update_image_vectors(manual_id)
            else:
                _update_image_vectors(manual_id, remove_only=True)
            _clear_caches(manual_id)
            STATUS[manual_id] = f"완료 ({now_kst()})"
        except Exception as e:
            STATUS[manual_id] = f"실패: {e}"
            print(f"⚠ 내부 문서 변환 실패 {manual_id}: {e}")


@router.post("/admin/documents")
async def upload(file: UploadFile = File(...), manual_id: str = Form(...), manual_name: str = Form(...),
                 product: str = Form("Label Scale"), region: str = Form("ALL"), models: str = Form(""),
                 language: str = Form("ko"), min_role: str = Form("partner"), doc_type: str = Form(""),
                 x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    if not re.fullmatch(r"[A-Za-z0-9_\-]{3,40}", manual_id):
        raise HTTPException(400, "문서 ID는 영문·숫자·_- 3~40자")
    if any(r["manual_id"] == manual_id for r in storage.catalog_rows() if not r["_private"]):
        raise HTTPException(400, "공개 문서와 같은 ID입니다.")
    from protocol import guess_doc_type
    doc_type = doc_type or guess_doc_type(file.filename or "", manual_id, manual_name)
    if doc_type not in {t["id"] for t in lists.load()["doc_types"]}:
        raise HTTPException(400, "문서 유형 값이 올바르지 않습니다.")
    data = await file.read()
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "PDF 파일만 올릴 수 있습니다.")
    pdf_rel = f"manuals/{manual_id}.pdf"
    (storage.PRIVATE_DIR / "manuals").mkdir(parents=True, exist_ok=True)
    (storage.PRIVATE_DIR / pdf_rel).write_bytes(data)
    rows = [r for r in _private_rows() if r["manual_id"] != manual_id]
    rows.append(dict(manual_id=manual_id, product=product, region=region, models=models, language=language,
                     manual_name=manual_name, pdf_path=pdf_rel, min_role=min_role, doc_type=doc_type))
    _write_catalog(rows)
    STATUS[manual_id] = "대기 중"
    threading.Thread(target=_build, args=(manual_id,), daemon=True).start()
    return {"ok": True, "manual_id": manual_id, "message": "업로드 완료. 변환은 몇 분 걸립니다."}


@router.get("/admin/documents")
def list_docs(x_admin_token: str | None = Header(default=None)):
    """공개(GitHub) + 내부 문서 전체 (관리 페이지 폴더 보기용)"""
    _check(x_admin_token)
    out = []
    for r in storage.catalog_rows():
        built = (storage.index_dir(r["manual_id"]) / f"{r['manual_id']}.json").exists()
        out.append({k: r.get(k, "") for k in ("manual_id", "manual_name", "product", "models", "region", "language", "min_role")}
                   | {"doc_type": r.get("doc_type") or "user"}
                   | {"private": r["_private"], "status": STATUS.get(r["manual_id"], "완료" if built else "변환 안 됨")})
    return out


@router.delete("/admin/documents/{manual_id}")
def delete_doc(manual_id: str, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    rows = _private_rows()
    if not any(r["manual_id"] == manual_id for r in rows):
        raise HTTPException(404, "없는 문서입니다.")
    pdf = storage.pdf_path(manual_id)
    _update_image_vectors(manual_id, remove_only=True)
    _write_catalog([r for r in rows if r["manual_id"] != manual_id])
    pdf.unlink(missing_ok=True)
    for old in (storage.PRIVATE_DIR / "index").glob(f"{manual_id}*"):
        old.unlink()
    shutil.rmtree(storage.PRIVATE_DIR / "figure_images" / manual_id, ignore_errors=True)
    shutil.rmtree(storage.PRIVATE_DIR / "page_images" / manual_id, ignore_errors=True)
    _clear_caches(manual_id)
    STATUS.pop(manual_id, None)
    return {"ok": True}


@router.post("/admin/rebuild-images")
def rebuild_images(x_admin_token: str | None = Header(default=None)):
    """공개 매뉴얼 그림 벡터·사진 종류 벡터 다시 만들기 (공개 매뉴얼을 바꿨을 때)"""
    _check(x_admin_token)

    def run():
        import image_ai
        from step7_build_image_index import build_all
        STATUS["_images"] = "공개 매뉴얼 그림 변환 중"
        try:
            build_all(image_ai.server_index_dir())
            image_ai.reload_index()
            STATUS["_images"] = f"완료 ({now_kst()})"
        except Exception as e:
            STATUS["_images"] = f"실패: {e}"
    threading.Thread(target=run, daemon=True).start()
    return {"ok": True, "message": "변환 시작 (몇 분 소요)"}


def train_router():
    import router_model
    STATUS["_router"] = "학습 시작"
    try:
        rep = router_model.train(lambda m: STATUS.__setitem__("_router", m))
        STATUS["_router"] = f"완료 ({rep['trained_at']})"
    except Exception as e:
        STATUS["_router"] = f"실패: {e}"
        print(f"⚠ 이관 AI 학습 실패: {e}")


@router.post("/admin/train-router")
def train_router_api(x_admin_token: str | None = Header(default=None)):
    """이관 AI(e5 + 로지스틱 회귀) 다시 학습 — 학습 데이터를 바꿨을 때"""
    _check(x_admin_token)
    threading.Thread(target=train_router, daemon=True).start()
    return {"ok": True, "message": "학습 시작 (1~3분)"}


@router.get("/admin/router-report")
def router_report(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import router_model
    path = router_model.report_path()
    rep = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"status": STATUS.get("_router", "대기"), "report": rep}


@router.get("/admin/status")
def admin_status(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import image_ai
    vecs, meta = image_ai._figure_index()
    return {"image_index": STATUS.get("_images", "자동"), "figure_vectors": 0 if vecs is None else len(meta),
            "photo_types_ready": bool(image_ai._type_vectors())}


PAGE_FILE = Path(__file__).parent / "admin_page.html"


@router.get("/admin", response_class=HTMLResponse)
def admin_page():
    return PAGE_FILE.read_text(encoding="utf-8")


# ── 제품·모델 목록 ─────────────────────────────
@router.get("/products")
def public_products():
    """Lovable 챗봇 선택창용 (로그인 불필요): {제품군: [모델…]}"""
    import products
    return products.visible()


@router.get("/admin/products")
def admin_products(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import products
    return products.full()


class ProductsBody(BaseModel):
    products: list[dict]


@router.post("/admin/products")
def save_products(body: ProductsBody, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import products
    try:
        r = products.save(body.products)
    except ValueError as e:
        raise HTTPException(400, str(e))
    for row in _private_rows():
        _clear_caches(row["manual_id"])
    return r


# ── 노션 기능 매뉴얼 묶음 ─────────────────────
@router.get("/admin/notion")
def notion_status(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import notion_kb
    return notion_kb.summary()


@router.post("/admin/notion")
async def notion_upload(file: UploadFile = File(...), x_admin_token: str | None = Header(default=None)):
    """Claude 가 노션에서 만든 묶음(JSON)을 올림 → 백그라운드로 합치기·사진 내려받기·검색 변환"""
    _check(x_admin_token)
    import notion_kb
    if not storage.PRIVATE_DIR:
        raise HTTPException(400, "PRIVATE_DIR(Railway Volume)이 없어 저장할 수 없습니다.")
    if notion_kb._lock.locked():
        raise HTTPException(409, "이전 노션 묶음을 처리하는 중입니다. 잠시 후 다시 올려 주세요.")
    try:
        bundle = json.loads((await file.read()).decode("utf-8"))
        entries = notion_kb.validate(bundle)
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(400, f"노션 묶음 파일을 읽을 수 없습니다: {e}")
    threading.Thread(target=notion_kb.import_bundle, args=(bundle,), daemon=True).start()
    n_img = sum(len(e.get("images", [])) for e in entries)
    return {"ok": True, "message": f"노션 묶음({'전체' if bundle['mode'] == 'full' else '변경분'}) 항목 {len(entries)}개 · 사진 {n_img}장 "
                                   f"가져오는 중입니다. 사진 주소는 1시간만 유효해서 지금 바로 내려받습니다."}


class FeedbackDone(BaseModel):
    id: str
    done: bool = True
    password: str = ""         # 잘못 누름 방지: 처리 완료·되돌리기 때 관리자 비밀번호를 한 번 더 받음


@router.get("/admin/feedback")
def feedback_list(request: Request, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import feedback
    from main import img_url                       # 그림 주소(서명 1시간)는 볼 때마다 새로 만듦
    import notion_kb
    base = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https":
        base = base.replace("http://", "https://", 1)
    data = feedback.listing()
    for x in data["items"]:
        urls = {}
        for f in x.get("figures") or []:
            kind = "notion-image" if f["manual_id"] == notion_kb.MANUAL_ID else "figure-image"
            urls[f["id"]] = img_url(base, kind, f["manual_id"], f["local_id"])
        x["figure_urls"] = urls
    return data


@router.post("/admin/feedback/done")
def feedback_done(body: FeedbackDone, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    real = os.getenv("ADMIN_TOKEN", "")
    if not body.password or not __import__("hmac").compare_digest(body.password, real):
        raise HTTPException(403, "관리자 비밀번호가 맞지 않아요. 처리하지 않았어요.")
    import feedback
    feedback.set_done(body.id, body.done)
    return {"ok": True}


class NotionSyncBody(BaseModel):
    dry_run: bool = True     # True: 미리보기만 (저장 안 함)
    force: bool = False      # True: 안 바뀐 항목도 다시 읽기 (사진 다시 받기 포함)


@router.post("/admin/notion/sync")
def notion_sync_start(body: NotionSyncBody, x_admin_token: str | None = Header(default=None)):
    """노션 '저울 기능 매뉴얼 DB'를 서버가 직접 읽어 옴 (NOTION_TOKEN 필요)"""
    _check(x_admin_token)
    import notion_kb
    import notion_sync
    if not notion_sync.token():
        raise HTTPException(400, "Railway 환경변수 NOTION_TOKEN 이 없습니다. 노션 내부 연결 시크릿을 넣어 주세요.")
    if not storage.PRIVATE_DIR:
        raise HTTPException(400, "PRIVATE_DIR(Railway Volume)이 없어 저장할 수 없습니다.")
    if notion_kb._lock.locked() or not notion_sync.start(body.dry_run, body.force):
        raise HTTPException(409, "노션 가져오기를 이미 처리하는 중입니다. 잠시 후 다시 눌러 주세요.")
    return {"ok": True, "message": "노션에서 " + ("미리보기를 만드는 중입니다 (저장 안 함)." if body.dry_run
                                               else "바뀐 항목을 가져오는 중입니다.")}


# ── 목록 설정: 문서 유형 · 지역 · 언어 ─────────
def _list_usage():
    """항목별 문서 수 (공개 + 내부). 지역 칸은 'KR;JP' 처럼 여러 개일 수 있음"""
    used = {"doc_types": {}, "regions": {}, "languages": {}}
    for r in storage.catalog_rows():
        t = r.get("doc_type") or "user"
        used["doc_types"][t] = used["doc_types"].get(t, 0) + 1
        for g in (r.get("region") or "").split(";"):
            if g.strip() and g.strip() != "ALL":
                used["regions"][g.strip()] = used["regions"].get(g.strip(), 0) + 1
        lang = (r.get("language") or "").strip()
        if lang:
            used["languages"][lang] = used["languages"].get(lang, 0) + 1
    return used


@router.get("/admin/lists")
def admin_lists(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    return lists.load() | {"usage": _list_usage()}


class ListsBody(BaseModel):
    doc_types: list[dict]
    regions: list[dict]
    languages: list[dict]


@router.post("/admin/lists")
def save_lists(body: ListsBody, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    try:
        r = lists.save(body.model_dump(), _list_usage())
    except ValueError as e:
        raise HTTPException(400, str(e))
    return r | {"usage": _list_usage(), "message": "목록을 저장했어요. 문서 올리기 선택지에 바로 반영됩니다."}


# ── 문서 정보 수정 (PDF 다시 올리지 않고) ────────
class DocPatch(BaseModel):
    manual_name: str | None = None
    product: str | None = None
    models: str | None = None
    region: str | None = None
    language: str | None = None
    min_role: str | None = None
    doc_type: str | None = None
    rebuild: bool | None = None      # True 면 PDF 를 다시 올리지 않고 검색용·그림만 다시 변환


@router.patch("/admin/documents/{manual_id}")
def patch_doc(manual_id: str, body: DocPatch, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    rows = _private_rows()
    row = next((r for r in rows if r["manual_id"] == manual_id), None)
    if not row:
        raise HTTPException(404, "내부 문서만 수정할 수 있습니다.")
    old_type = row.get("doc_type") or "user"
    rebuild = bool(body.rebuild)
    for k, v in body.model_dump(exclude_none=True, exclude={"rebuild"}).items():
        row[k] = v.strip() if isinstance(v, str) else v
    if row.get("min_role") not in ("user", "partner", "rnd"):
        raise HTTPException(400, "공개 범위 값이 올바르지 않습니다.")
    if (row.get("doc_type") or "user") not in {t["id"] for t in lists.load()["doc_types"]}:
        raise HTTPException(400, "문서 유형 값이 올바르지 않습니다.")
    _write_catalog(rows)
    _clear_caches(manual_id)
    if rebuild or lists.doc_mode(row.get("doc_type")) != lists.doc_mode(old_type):   # 답변 방식이 바뀌면 다시 변환
        STATUS[manual_id] = "대기 중 (다시 변환)"
        threading.Thread(target=_build, args=(manual_id,), daemon=True).start()
        return {"ok": True, "message": f"{row['manual_name']} 다시 변환을 시작했어요(몇 분)."}
    return {"ok": True, "message": f"{row['manual_name']} 정보를 수정했어요."}


# ── 용어 사전 ──────────────────────────────────
@router.get("/admin/display-phrases")
def display_phrases(q: str = "", x_admin_token: str | None = Header(default=None)):
    """사진 글자 보정에 쓰는 화면 문구 목록 (문서별). q 가 있으면 그 글자가 들어간 것만"""
    _check(x_admin_token)
    import segfix
    import storage
    from rag import load_index
    out = {}
    for r in storage.catalog_rows():
        mid = r["manual_id"]
        ph = segfix.known_phrases([mid], lambda m: load_index(m)[0])
        if q:
            ph = [p for p in ph if q.lower() in p.lower()]
        out[mid] = ph
    return {"phrases": out}


@router.get("/admin/glossary")
def glossary_list(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import glossary
    data = glossary.load()
    return {"terms": glossary.all_terms(), "notion_off": data.get("notion_off", {}),
            "notion_hidden_rows": data.get("notion_hidden_rows", []), "missed": glossary.missed()[:100]}


class GlossaryBody(BaseModel):
    terms: list[dict]
    notion_off: dict = {}
    notion_hidden_rows: list[str] = []


@router.post("/admin/glossary")
def glossary_save(body: GlossaryBody, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import glossary
    try:
        r = glossary.save(body.terms, body.notion_off, body.notion_hidden_rows)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return r | {"message": f"용어 사전을 저장했어요 ({r['count']}개). 바로 적용됩니다."}


class GlossaryTest(BaseModel):
    question: str
    product: str = "Label Scale"


@router.post("/admin/glossary/test")
def glossary_test(body: GlossaryTest, x_admin_token: str | None = Header(default=None)):
    """넓혀진 검색어 + 1순위 결과 (기능 매뉴얼 → 없으면 사용자 매뉴얼)"""
    _check(x_admin_token)
    import glossary
    import notion_kb
    import rag
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "질문을 입력해 주세요.")
    m = glossary.matches(q, body.product)
    expanded = glossary.expand(q, body.product, count=False)
    top = None
    pools = rag.notion_pools(body.product, "", "", "rnd")
    pool = pools["normal"] + pools["restricted"]
    if pool:
        r = notion_kb.search(expanded, q, pool, 1, rag.keyword_score, rag.embed_query, expanded)
        if r and r[0][3]:
            e = r[0][1]
            body_txt = notion_kb.section(e, "기능 설명") or (e.get("text") or "")
            top = {"where": notion_kb.source_name(e), "title": f"{e.get('code', '')} {e.get('title', '')}".strip(),
                   "define": bool(e.get("is_define")), "snippet": re.sub(r"\s+", " ", body_txt)[:120]}
    if not top:
        token = rag._PRODUCT.set(body.product)
        try:
            ms = rag.select_manuals(body.product, "", "", "rnd")
            hits = rag.search_manuals(ms, q, top_k=1) if ms else []
        finally:
            rag._PRODUCT.reset(token)
        if hits:
            h = hits[0]
            top = {"where": h.get("manual_name", ""), "title": f"{h.get('printed_page') or h.get('page')}쪽",
                   "define": False, "snippet": re.sub(r"\s+", " ", h.get("text", ""))[:120]}
    return {"matches": [{"found": a, "add": b} for a, b, _ in m], "expanded": expanded, "top": top}


class MissedBody(BaseModel):
    q: str


@router.post("/admin/glossary/missed-clear")
def glossary_missed_clear(body: MissedBody, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import glossary
    glossary.clear_missed(body.q)
    return {"ok": True}


# ── 알림 메일 ─────────────────────────────────────────
class MailSettings(BaseModel):
    enabled: bool | None = None
    method: str | None = None             # brevo / smtp
    api_key: str | None = None            # 비워 두면 기존 키 유지
    from_addr: str | None = None
    from_name: str | None = None
    host: str | None = None
    port: int | None = None
    security: str | None = None
    username: str | None = None
    password: str | None = None          # 비워 두면 기존 비밀번호 유지
    clear_password: bool = False
    status_url: str | None = None
    new_token: bool = False


@router.get("/admin/mail")
def mail_get(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import mailer
    return mailer.public_settings()


@router.post("/admin/mail")
def mail_save(body: MailSettings, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import mailer
    if body.from_addr is not None and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", body.from_addr.strip()):
        raise HTTPException(400, "보내는 메일 주소 형식을 확인해 주세요.")
    data = body.model_dump()
    if data.get("from_addr"):
        data["from_addr"] = data["from_addr"].strip()
    return {**mailer.save(data), "message": "알림 메일 설정을 저장했어요."}


class MailTest(BaseModel):
    to: str


@router.post("/admin/mail/test")
def mail_test(body: MailTest, x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    import mailer
    s = mailer.load()
    sample = {"ticket_no": "CAS-TEST-0001", "product": "Label Scale", "model": "CL5200N", "country": "South Korea",
              "question": "테스트 메일입니다", "status": "open"}
    subj, text, html_body = mailer.build("created", sample, "ko", s.get("status_url"))
    try:
        mailer.send(body.to.strip(), "[테스트] " + subj, text, html_body, s)
    except Exception as e:
        raise HTTPException(400, "테스트 메일 실패: " + mailer.explain(e))
    return {"ok": True, "message": f"{body.to} 로 테스트 메일을 보냈어요. 받은편지함(또는 스팸함)을 확인해 주세요."}


class TicketNotify(BaseModel):
    event: str                     # created / status / reply
    to: str
    lang: str = "ko"               # 질문이 한글이 아니면 en
    ticket: dict


@router.post("/notify/ticket")
def notify_ticket(body: TicketNotify, x_notify_token: str | None = Header(default=None)):
    """화면(Lovable)에서 티켓 접수·상태 변경·담당자 답변 때 부름 → 접수자에게 알림 메일"""
    import hmac as _h
    import mailer
    s = mailer.load()
    if not x_notify_token or not _h.compare_digest(x_notify_token, s.get("notify_token") or ""):
        raise HTTPException(401, "연동 키가 맞지 않습니다.")
    if body.event not in ("created", "status", "reply"):
        raise HTTPException(400, "event 는 created / status / reply 중 하나")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", (body.to or "").strip()):
        return {"ok": False, "sent": False, "reason": "받는 메일 주소가 없거나 형식이 아님"}
    if not s.get("enabled"):
        return {"ok": True, "sent": False, "reason": "알림 메일이 꺼져 있음 (서버 관리 > 알림 메일)"}
    subj, text, html_body = mailer.build(body.event, body.ticket, "en" if body.lang == "en" else "ko", s.get("status_url"))
    try:
        mailer.send(body.to.strip(), subj, text, html_body, s)
    except Exception as e:
        print(f"⚠ 알림 메일 실패 {body.ticket.get('ticket_no')}: {e}")
        return {"ok": False, "sent": False, "reason": mailer.explain(e)}
    return {"ok": True, "sent": True}


@router.get("/notify/sender")
def notify_sender():
    """티켓 보드에 '알림 메일 발송 주소'를 보기용으로 표시 (주소만, 비밀번호·설정은 안 줌)"""
    import mailer
    s = mailer.load() if storage.PRIVATE_DIR else mailer.DEFAULTS
    return {"from_addr": s.get("from_addr", ""), "enabled": bool(s.get("enabled"))}
