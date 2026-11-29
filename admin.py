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
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

import storage

router = APIRouter()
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
            _update_image_vectors(manual_id)
            _clear_caches(manual_id)
            STATUS[manual_id] = f"완료 ({time.strftime('%Y-%m-%d %H:%M')})"
        except Exception as e:
            STATUS[manual_id] = f"실패: {e}"
            print(f"⚠ 내부 문서 변환 실패 {manual_id}: {e}")


@router.post("/admin/documents")
async def upload(file: UploadFile = File(...), manual_id: str = Form(...), manual_name: str = Form(...),
                 product: str = Form("Label Scale"), region: str = Form("ALL"), models: str = Form(""),
                 language: str = Form("ko"), min_role: str = Form("partner"),
                 x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    if not re.fullmatch(r"[A-Za-z0-9_\-]{3,40}", manual_id):
        raise HTTPException(400, "문서 ID는 영문·숫자·_- 3~40자")
    if any(r["manual_id"] == manual_id for r in storage.catalog_rows() if not r["_private"]):
        raise HTTPException(400, "공개 문서와 같은 ID입니다.")
    data = await file.read()
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "PDF 파일만 올릴 수 있습니다.")
    pdf_rel = f"manuals/{manual_id}.pdf"
    (storage.PRIVATE_DIR / "manuals").mkdir(parents=True, exist_ok=True)
    (storage.PRIVATE_DIR / pdf_rel).write_bytes(data)
    rows = [r for r in _private_rows() if r["manual_id"] != manual_id]
    rows.append(dict(manual_id=manual_id, product=product, region=region, models=models, language=language,
                     manual_name=manual_name, pdf_path=pdf_rel, min_role=min_role))
    _write_catalog(rows)
    STATUS[manual_id] = "대기 중"
    threading.Thread(target=_build, args=(manual_id,), daemon=True).start()
    return {"ok": True, "manual_id": manual_id, "message": "업로드 완료. 변환은 몇 분 걸립니다."}


@router.get("/admin/documents")
def list_docs(x_admin_token: str | None = Header(default=None)):
    _check(x_admin_token)
    return [{k: r[k] for k in ("manual_id", "manual_name", "models", "region", "min_role")}
            | {"status": STATUS.get(r["manual_id"], "완료" if (storage.PRIVATE_DIR / "index" / f"{r['manual_id']}.json").exists() else "변환 안 됨")}
            for r in _private_rows()]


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
            STATUS["_images"] = f"완료 ({time.strftime('%Y-%m-%d %H:%M')})"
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


ADMIN_PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>내부 문서 관리</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:32px auto;padding:0 16px;color:#222}
label{display:block;margin:10px 0 4px;font-size:14px}input,select{width:100%;padding:8px;box-sizing:border-box}
button{margin-top:14px;padding:10px 16px;background:#0b4ea2;color:#fff;border:0;border-radius:6px;cursor:pointer}
table{width:100%;border-collapse:collapse;margin-top:12px;font-size:14px}td,th{border-bottom:1px solid #ddd;padding:6px;text-align:left}
#msg{margin-top:10px;font-size:14px}</style>
<h2>내부 문서 관리 (GitHub에 올리지 않는 문서)</h2>
<label>관리자 비밀번호</label><input id="tok" type="password" autocomplete="off">
<h3>문서 올리기</h3>
<label>PDF 파일</label><input id="file" type="file" accept="application/pdf">
<label>문서 ID (영문, 예: CL5200N_TS_EN)</label><input id="id" value="CL5200N_TS_EN">
<label>문서 이름</label><input id="name" value="CL5200N 트러블슈팅 가이드(영문)">
<label>제품군</label><input id="product" value="Label Scale">
<label>적용 모델 (; 로 구분, 비우면 전체)</label><input id="models" value="CL5200N">
<label>지역</label><select id="region"><option>ALL</option><option>KR</option><option>UN</option></select>
<label>언어</label><select id="lang"><option value="en">영어</option><option value="ko">한국어</option></select>
<label>공개 범위 (이 권한 이상만 검색·답변에 사용)</label>
<select id="role"><option value="partner">Partner 이상</option><option value="rnd">R&D만</option><option value="user">전체(User 포함)</option></select>
<button onclick="up()">올리기</button><div id="msg"></div>
<h3>등록된 내부 문서 <button onclick="load()">새로고침</button></h3><table id="list"></table>
<h3>사진 분석 AI 상태</h3><div id="img">-</div>
<button onclick="rebuild()">공개 매뉴얼 그림 다시 변환</button>
<h3>이관 AI (e5 + 로지스틱 회귀)</h3><div id="rt">-</div>
<button onclick="trainR()">이관 AI 다시 학습</button><div id="rep"></div>
<script>
const H=()=>({'x-admin-token':document.getElementById('tok').value});
async function up(){const f=document.getElementById('file').files[0];if(!f){msg('PDF를 선택하세요');return}
 const d=new FormData();d.append('file',f);d.append('manual_id',v('id'));d.append('manual_name',v('name'));
 d.append('product',v('product'));d.append('models',v('models'));d.append('region',v('region'));d.append('language',v('lang'));d.append('min_role',v('role'));
 msg('올리는 중...');const r=await fetch('/admin/documents',{method:'POST',headers:H(),body:d});const j=await r.json();
 msg(r.ok?j.message:('오류: '+j.detail));load()}
async function load(){const r=await fetch('/admin/documents',{headers:H()});const j=await r.json();
 if(!r.ok){msg('오류: '+j.detail);return}
 document.getElementById('list').innerHTML='<tr><th>ID</th><th>이름</th><th>공개 범위</th><th>상태</th><th></th></tr>'+
 j.map(x=>`<tr><td>${x.manual_id}</td><td>${x.manual_name}</td><td>${x.min_role}</td><td>${x.status}</td><td><button onclick="del('${x.manual_id}')">삭제</button></td></tr>`).join('')}
async function status(){const r=await fetch('/admin/status',{headers:H()});if(!r.ok)return;const j=await r.json();
 document.getElementById('img').textContent=`그림 벡터 ${j.figure_vectors}개 / 사진 종류 판별 ${j.photo_types_ready?'준비됨':'준비 중'} / ${j.image_index}`}
async function rebuild(){const r=await fetch('/admin/rebuild-images',{method:'POST',headers:H()});const j=await r.json();msg(r.ok?j.message:'오류: '+j.detail)}
async function trainR(){const r=await fetch('/admin/train-router',{method:'POST',headers:H()});const j=await r.json();msg(r.ok?j.message:'오류: '+j.detail)}
async function rep(){const r=await fetch('/admin/router-report',{headers:H()});if(!r.ok)return;const j=await r.json();
 document.getElementById('rt').textContent='상태: '+j.status;const c=(j.report||{}).cv;if(!c)return;
 const name={category:'유형',urgency:'긴급도',escalate:'이관 필요',team:'담당 팀'};const pct=x=>(x*100).toFixed(1)+'%';
 let h='<table><tr><th>항목</th><th>개선 전 (나이브 베이즈)</th><th>개선 후 (e5+로지스틱)</th></tr>';
 for(const k of Object.keys(name)){h+=`<tr><td>${name[k]}</td><td>${pct(c[k].before_nb)}</td><td>${pct(c[k].after_e5_lr)}${c[k].after_hybrid?' / 규칙 결합 '+pct(c[k].after_hybrid):''}</td></tr>`}
 h+='</table><p>학습 문장 '+j.report.n_train+'개 · 5겹 교차검증 · '+j.report.trained_at+'</p>';
 h+='<h4>오타·다른 표현 시험 ('+j.report.robust_score+' 정답)</h4><table><tr><th>문장</th><th>유형</th><th>이관</th></tr>'+
  j.report.robust_tests.map(t=>`<tr><td>${t.text}</td><td>${t.category} ${t.category_ok?'✅':'❌'}</td><td>${t.escalate} (${(t.p_escalate*100).toFixed(0)}%) ${t.escalate_ok?'✅':'❌'}</td></tr>`).join('')+'</table>';
 document.getElementById('rep').innerHTML=h}
async function del(id){if(!confirmBox(id))return;const r=await fetch('/admin/documents/'+id,{method:'DELETE',headers:H()});msg(r.ok?'삭제됨':'삭제 실패');load()}
function confirmBox(id){return document.getElementById('id').value===id||(msg('삭제하려면 위 문서 ID 칸에 '+id+' 를 입력한 뒤 다시 누르세요'),false)}
const v=id=>document.getElementById(id).value;const msg=t=>document.getElementById('msg').textContent=t;
setInterval(()=>{if(document.getElementById('tok').value){load();status();rep()}},10000);
</script></html>"""


@router.get("/admin", response_class=HTMLResponse)
def admin_page():
    return ADMIN_PAGE
