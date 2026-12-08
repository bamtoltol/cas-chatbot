"""
[4단계] FastAPI 서버 - Lovable 화면이 호출할 API
실행: uvicorn main:app --reload
테스트: 브라우저에서 http://localhost:8000/docs
"""
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from figures import figure_image
from page_images import page_image
import re
import storage
import notion_kb
from admin import router as admin_router
from auth import resolve_role
from rag import answer

app = FastAPI(title="CAS 기술지원 챗봇 API")
app.include_router(admin_router)     # /admin : 내부 문서 업로드 (관리자 비밀번호 필요)


def _private(manual_id: str) -> bool:
    return manual_id == notion_kb.MANUAL_ID or storage.is_private(manual_id)    # 노션 기능 매뉴얼은 항상 내부 문서


def img_url(base: str, kind: str, manual_id: str, item) -> str:
    """이미지 주소. 내부 문서는 볼 권한이 확인된 응답에만 서명(1시간 유효)을 붙여 줌"""
    if manual_id == notion_kb.MANUAL_ID:
        kind = "notion-image"
    path = f"/{kind}/{manual_id}/{item}"
    return base + path + (("?" + storage.sign(path)) if _private(manual_id) else "")


def guard(kind: str, manual_id: str, item, exp, sig):
    if _private(manual_id) and not storage.verify(f"/{kind}/{manual_id}/{item}", exp, sig):
        raise HTTPException(status_code=403, detail="볼 수 있는 권한이 없는 문서입니다.")

# Lovable(다른 주소의 웹페이지)에서 이 API를 호출할 수 있도록 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 시연용. 실제 운영 시에는 Lovable 주소만 허용
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    product: str = "Label Scale"      # Label Scale / Simple Weight Scale
    model: str = "CL5200N"
    country: str = "South Korea"
    firmware: str = "V1.95.1"
    revision: str = "R4043"
    role: str = "User"                # 참고용. 실제 권한은 로그인 토큰으로 서버가 판단
    view_as: str = ""                 # 'User'·'Partner': 로그인한 권한보다 낮은 권한으로 답변 보기 (높이는 건 불가)
    question: str = "용지 위치가 안 맞아요"
    images: list[str] = []            # 첨부 사진 (base64 또는 data:image/...;base64,...) 최대 3장


@app.get("/")
def health():
    return {"status": "ok", "message": "CAS 기술지원 챗봇 API 동작 중"}


def view_role(actual: str, view_as: str) -> str:
    """'다른 권한으로 보기': 로그인한 권한보다 낮은 권한만 허용 (User 계정이 R&D 로 올리는 건 무시)"""
    from rag import ROLE_LEVEL, ROLE_LABEL, normalize_role
    if not (view_as or "").strip():
        return actual
    a, v = normalize_role(actual), normalize_role(view_as)
    return ROLE_LABEL[v] if ROLE_LEVEL[v] < ROLE_LEVEL[a] else actual


@app.get("/auth/whoami")
def whoami(authorization: str | None = Header(default=None)):
    """로그인 권한 진단 (화면에서 Authorization 헤더와 함께 호출)"""
    import auth
    return auth.diagnose(authorization)


@app.post("/chat")
def chat(req: ChatRequest, request: Request, authorization: str | None = Header(default=None)):
    images = decode_images(req.images)
    if not req.question.strip() and not images:
        raise HTTPException(status_code=400, detail="문의 내용이나 사진을 입력해주세요.")
    who = resolve_role(authorization)          # 로그인 토큰 → 실제 권한 (없으면 User)
    role = view_role(who["role"], req.view_as)
    result = None
    for attempt in range(2):       # 일시 오류(동시 요청 몰림 등)는 한 번 더 시도
        try:
            result = answer(req.question, product=req.product, model=req.model,
                            country=req.country, firmware=req.firmware,
                            revision=req.revision, role=role, images=images)
            break
        except Exception as e:
            print(f"⚠ /chat 처리 오류 (시도 {attempt + 1}): {e}")
            if attempt == 1:
                raise HTTPException(status_code=500, detail=f"처리 중 오류: {e}")
            import time as _t
            _t.sleep(1.5)
    result["user"] = {"name": who["name"], "verified": who["verified"]}
    if req.question.strip() and not result.get("found") and not result.get("catalog"):
        try:                                       # 관리 페이지 '못 찾은 질문' (용어 추가 후보)
            import glossary
            glossary.log_missed(req.question, req.product)
        except Exception as e:
            print(f"⚠ 못 찾은 질문 기록 실패: {e}")

    # 근거 페이지·그림마다 이미지 전체 주소 추가 → 화면에서 <img src="..."> 로 바로 표시
    base = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https":   # Railway 등 배포 환경
        base = base.replace("http://", "https://", 1)
    for s in result.get("sources", []):
        if not s.get("page"):                          # 목록 카드의 출처(목차 등)는 그림 없음
            s["image_url"] = None
            continue
        if s["manual_id"] == notion_kb.MANUAL_ID:      # 노션 항목: 근거 '쪽' 그림 대신 첫 사진
            e = notion_kb.load()[0][s["page"] - 1]
            first = next((im for im in e.get("images", []) if im.get("saved")), None)
            s["image_url"] = img_url(base, "notion-image", s["manual_id"], f"{e['id']}_{first['n']}") if first else None
            continue
        s["image_url"] = img_url(base, "page-image", s["manual_id"], s["page"])
    for pr in result.get("prerequisites", []):       # '먼저 필요한 설정' 접힘 칸의 사진
        for f in pr.get("figures", []):
            f["image_url"] = img_url(base, "notion-image", f["manual_id"], f["local_id"])
        mp = pr.get("manual_page")                    # 사용자 매뉴얼 그 쪽 전체 그림 ('매뉴얼 쪽 보기')
        pr["page_image_url"] = img_url(base, "page-image", mp["manual_id"], mp["page"]) if mp else None
    # 응답을 보내기 전에 그림 파일을 미리 만들어 둠 (화면이 요청하는 즉시 표시되도록)
    for f in result.get("figures", []):
        if f["manual_id"] == notion_kb.MANUAL_ID:
            f["image_url"] = img_url(base, "notion-image", f["manual_id"], f["local_id"])
            continue
        try:
            figure_image(f["manual_id"], f["local_id"])
        except Exception as e:
            print(f"⚠ 그림 미리 생성 실패 {f['id']}: {e}")
        f["image_url"] = img_url(base, "figure-image", f["manual_id"], f["local_id"])
    # 사진과 비슷한 매뉴얼 그림 주소
    for p in result.get("photo_analysis", []):
        for m in p["matches"]:
            m["image_url"] = img_url(base, "figure-image", m["manual_id"], m["fig_id"])
    return result


class ImageRef(BaseModel):
    kind: str          # figure-image / page-image / notion-image
    manual_id: str
    item: str          # 그림 번호(local_id) · 쪽 번호 · 노션 '항목id_n'


class ImageUrlsRequest(BaseModel):
    items: list[ImageRef] = []


def _can_view(manual_id: str, item: str, role: str) -> bool:
    """이 권한으로 그 문서(그림)를 볼 수 있는지 — 처음 답변 때와 같은 기준"""
    from rag import ROLE_LEVEL, normalize_role
    level = ROLE_LEVEL[normalize_role(role)]
    if manual_id == notion_kb.MANUAL_ID:
        m = re.fullmatch(r"([0-9a-f-]{32,36})_\d{1,3}", item)
        e = next((x for x in notion_kb.load()[0] if m and x.get("id") == m.group(1)), None)
        return bool(e) and notion_kb.role_ok(e, normalize_role(role))
    row = next((r for r in storage.catalog_rows() if r["manual_id"] == manual_id), None)
    if row is None:
        return not _private(manual_id)               # 공개 매뉴얼(GitHub 관리)
    return ROLE_LEVEL.get(normalize_role(row.get("min_role") or "user"), 0) <= level


class FeedbackRequest(BaseModel):
    helpful: bool
    question: str = ""
    answer: str = ""
    comment: str = ""
    product: str = ""
    model: str = ""
    country: str = ""
    sources: list = []
    figures: list = []         # 답변의 figures 그대로 ({id, manual_id, local_id}) → 관리 페이지에서 그림으로 보여 줌
    feedback_id: str = ""      # 이미 보낸 피드백에 의견만 덧붙일 때


@app.post("/feedback")
def post_feedback(req: FeedbackRequest, authorization: str | None = Header(default=None)):
    """답변 아래 '도움이 됐나요? 예/아니요' → 관리 페이지 '피드백' 탭"""
    import feedback
    if req.feedback_id:
        feedback.comment(req.feedback_id, req.comment)
        return {"ok": True, "id": req.feedback_id}
    who = resolve_role(authorization)
    fid = feedback.add(req.model_dump() | {"role": who["role"]})
    return {"ok": bool(fid), "id": fid}


@app.post("/image-urls")
def image_urls(req: ImageUrlsRequest, request: Request, authorization: str | None = Header(default=None)):
    """이관된 문의처럼 나중에 다시 여는 화면용: 저장해 둔 그림 정보 → 새 서명 주소(1시간)
    로그인 토큰으로 권한을 다시 확인하고, 볼 수 없는 그림은 url 을 null 로 돌려줌"""
    who = resolve_role(authorization)
    base = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https":
        base = base.replace("http://", "https://", 1)
    out = []
    for it in req.items[:60]:
        kind = it.kind if it.kind in ("figure-image", "page-image", "notion-image") else None
        ok = bool(kind) and _can_view(it.manual_id, it.item, who["role"])
        out.append({"kind": it.kind, "manual_id": it.manual_id, "item": it.item,
                    "url": img_url(base, kind, it.manual_id, it.item) if ok else None})
    return {"role": who["role"], "items": out}


def decode_images(items: list) -> list:
    """base64 사진 → bytes (최대 3장, 장당 8MB)"""
    import base64
    out = []
    for s in (items or [])[:3]:
        try:
            data = base64.b64decode(s.split(",", 1)[1] if s.startswith("data:") else s)
        except Exception:
            raise HTTPException(status_code=400, detail="사진 형식이 올바르지 않습니다.")
        if len(data) > 8 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="사진은 장당 8MB 이하로 올려주세요.")
        out.append(data)
    return out


@app.on_event("startup")
def warm_image_ai():
    """서버가 켜질 때 이미지 모델을 백그라운드로 미리 불러옴"""
    import threading

    def run():
        from image_ai import warmup
        warmup()                                   # 이미지 AI (CLIP·OCR)
        try:                                       # 사진 화면 문구 목록 미리 만들기 (첫 사진 질문이 1분 넘게 걸리던 것)
            import segfix
            import storage
            from rag import load_index
            ids = [r["manual_id"] for r in storage.catalog_rows()]
            segfix.known_phrases(ids, lambda mid: load_index(mid)[0])
            print(f"✓ 화면 문구 목록 준비 ({len(ids)}개 문서)")
        except Exception as e:
            print(f"⚠ 화면 문구 목록 준비 실패: {e}")
        import router_model
        import text_ai
        text_ai.warmup()                           # 문장 의미 AI (e5)
        import json
        rp = router_model.report_path()
        trained_n = json.loads(rp.read_text(encoding="utf-8")).get("n_train") if rp.exists() else None
        if router_model.load() is None or trained_n != len(router_model.load_rows()):
            from admin import train_router       # 이관 AI가 없거나 학습 데이터가 바뀌었으면 자동 학습
            train_router()
    threading.Thread(target=run, daemon=True).start()
    import notion_sync
    notion_sync.auto_loop()                        # NOTION_SYNC_HOURS 가 있으면 노션 자동 가져오기


@app.post("/classify")
def classify_only(req: ChatRequest):
    """분류 모델만 실행 (Gemini 호출 없음)"""
    from intent_model import classify
    return classify(req.question)


@app.get("/figure-image/{manual_id}/{fig_id}")
def get_figure_image(manual_id: str, fig_id: str, exp: int | None = None, sig: str | None = None):
    """매뉴얼 속 그림(디스플레이 화면, 사진 등)만 잘라낸 PNG 반환"""
    guard("figure-image", manual_id, fig_id, exp, sig)
    try:
        return FileResponse(figure_image(manual_id, fig_id), media_type="image/png")
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/notion-image/{manual_id}/{item}")
def get_notion_image(manual_id: str, item: str, exp: int | None = None, sig: str | None = None):
    """노션 기능 매뉴얼 사진 (서명 필수)"""
    guard("notion-image", manual_id, item, exp, sig)
    m = re.fullmatch(r"([0-9a-f-]{32,36})_(\d{1,3})", item)
    path = notion_kb.image_path(m.group(1), int(m.group(2))) if m and manual_id == notion_kb.MANUAL_ID else None
    if not (path and path.exists()):
        raise HTTPException(status_code=404, detail="사진 없음")
    return FileResponse(path, media_type="image/png")


@app.get("/page-image/{manual_id}/{page}")
def get_page_image(manual_id: str, page: int, exp: int | None = None, sig: str | None = None):
    """매뉴얼 페이지를 PNG 이미지로 반환 (근거 페이지 그림 표시용)"""
    guard("page-image", manual_id, page, exp, sig)
    try:
        return FileResponse(page_image(manual_id, page), media_type="image/png")
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
