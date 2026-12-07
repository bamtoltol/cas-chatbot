"""
첨부 사진 분석 AI (외부 API 없이 서버 안에서 실행)
- CLIP ViT-B/32 (오픈소스 이미지 모델, ONNX) : 사진 → 숫자 512개(벡터)
    ① 사진 종류 판별 : 사진 벡터 ↔ 종류 설명 벡터(미리 계산) 비교
    ② 매뉴얼 그림 찾기: 사진 벡터 ↔ 매뉴얼·가이드 그림 벡터(미리 계산) 비교
- RapidOCR (오픈소스 OCR, ONNX) : 사진 속 에러코드·표시 글자 읽기 (설치 안 되어 있으면 건너뜀)

미리 계산하는 파일은 step7_build_image_index.py 가 만듦 (PC에서 한 번 실행)
"""
import io
import json
import os
import re
import threading
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).parent
MODEL_DIR = BASE / "data" / "models"
INDEX_DIR = BASE / "data" / "index"
HF = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/"
VISION_FILE = "onnx/vision_model_quantized.onnx"     # 이미지 → 벡터 (약 90MB)
FIG_VEC = INDEX_DIR / "image_vectors.npz"             # 공개 매뉴얼 그림 벡터 (PC에서 만든 경우)
TYPE_VEC = INDEX_DIR / "photo_type_vectors.json"      # 사진 종류 설명 벡터 (PC에서 만든 경우)


def server_index_dir():
    """서버가 직접 만든 벡터 파일 위치 (Railway Volume)"""
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "index" if d else None


def type_vec_path():
    d = server_index_dir()
    return d / "photo_type_vectors.json" if d and (d / "photo_type_vectors.json").exists() else TYPE_VEC


def public_vec_path():
    d = server_index_dir()
    return d / "public_image_vectors.npz" if d and (d / "public_image_vectors.npz").exists() else FIG_VEC

MATCH_MIN = float(os.getenv("IMG_MATCH_MIN", "0.80"))  # 이 이상이면 '같은 장면'으로 판단 (실제 사진으로 조정)

PHOTO_TYPES = {   # 종류: (한국어 이름, CLIP에게 줄 설명 문장들, 검색에 덧붙일 말)
    "display": ("디스플레이 화면", [
        "a photo of a scale LCD display showing numbers and text",
        "a photo of a digital screen with an error message",
        "a close-up photo of a blue display panel of a weighing scale"],
        "디스플레이 화면 표시 display"),
    "label": ("라벨 출력물", [
        "a photo of a printed sticker label with a barcode",
        "a photo of a price label printed by a label printer",
        "a photo of label paper roll inside a printer"],
        "라벨 인쇄 용지 label print"),
    "port": ("포트·케이블", [
        "a photo of an ethernet LAN port with LED lights",
        "a photo of cables plugged into the back of a device",
        "a photo of a network cable connector"],
        "랜 포트 이더넷 케이블 LED Ethernet LAN port Link LED"),
    "board": ("메인보드·내부", [
        "a photo of a green printed circuit board with connectors",
        "a photo of electronic components and wires inside a machine",
        "a close-up photo of a cable connector on a circuit board"],
        "메인보드 커넥터 로드셀 모듈 Mainboard connector load cell A/D module"),
    "other": ("기타", [
        "a photo of a weighing scale on a counter",
        "a photo of a room or a person",
        "a blurry photo"],
        ""),
}

_lock = threading.Lock()
_state = {}


# ── 모델 준비 ───────────────────────────────────
def _download(rel: str) -> Path:
    path = MODEL_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  이미지 모델 내려받는 중: {rel} (처음 한 번)")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(HF + rel, tmp)
        tmp.replace(path)
    return path


def _session():
    with _lock:
        if "sess" not in _state:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1          # 서버 CPU 1개 기준
            sess = ort.InferenceSession(str(_download(VISION_FILE)), opts,
                                        providers=["CPUExecutionProvider"])
            outs = [o.name for o in sess.get_outputs()]
            _state["sess"] = sess
            _state["out"] = "image_embeds" if "image_embeds" in outs else outs[0]
            _state["in"] = sess.get_inputs()[0].name
    return _state["sess"]


# ── 사진 → 벡터 ─────────────────────────────────
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preprocess(img: Image.Image) -> np.ndarray:
    """CLIP 입력 형식: 짧은 변 224로 줄이고 가운데 224x224 자르기 → 정규화"""
    img = img.convert("RGB")
    w, h = img.size
    s = 224 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    img = img.crop((l, t, l + 224, t + 224))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]          # (1, 3, 224, 224)


def embed_image(img) -> np.ndarray:
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    sess = _session()
    v = sess.run([_state["out"]], {_state["in"]: preprocess(img)})[0][0].astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


# ── 미리 계산된 벡터 불러오기 ────────────────────
def private_vec_path():
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "index" / "image_vectors.npz" if d else None


def _load_npz(path):
    if not path or not path.exists():
        return [], []
    z = np.load(path, allow_pickle=False)
    return list(z["vectors"].astype(np.float32)), json.loads(str(z["meta"]))


def _figure_index():
    """공개 문서 그림 벡터 + 내부 문서 그림 벡터(PRIVATE_DIR) 합치기"""
    if "fig" not in _state:
        v1, m1 = _load_npz(public_vec_path())
        v2, m2 = _load_npz(private_vec_path())
        _state["fig"] = (np.array(v1 + v2, dtype=np.float32) if (v1 or v2) else None, m1 + m2)
    return _state["fig"]


def reload_index():
    _state.pop("fig", None)
    _state.pop("types", None)


def _type_vectors():
    if "types" not in _state:
        path = type_vec_path()
        _state["types"] = ({k: np.array(v, dtype=np.float32) for k, v in
                            json.loads(path.read_text(encoding="utf-8")).items()}
                           if path.exists() else {})
    return _state["types"]


# ── ① 사진 종류 ─────────────────────────────────
def classify_type(vec: np.ndarray) -> dict:
    tv = _type_vectors()
    if not tv:
        return {"type": "other", "name": "기타", "conf": 0.0}
    keys = list(tv)
    sims = np.array([float((tv[k] @ vec).max()) for k in keys])   # 종류별 설명 문장 중 가장 비슷한 것
    p = np.exp(sims * 100) / np.exp(sims * 100).sum()            # CLIP 방식 확률 (온도 100)
    i = int(p.argmax())
    return {"type": keys[i], "name": PHOTO_TYPES[keys[i]][0], "conf": round(float(p[i]), 3),
            "probs": {k: round(float(x), 3) for k, x in zip(keys, p)}}


# ── ② 매뉴얼 그림 찾기 ──────────────────────────
def match_figures(vec: np.ndarray, allowed_manuals: set, top_k: int = 3) -> list:
    vecs, meta = _figure_index()
    if vecs is None:
        return []
    sims = vecs @ vec
    out = []
    for i in np.argsort(-sims):
        m = meta[i]
        if m["manual_id"] not in allowed_manuals:     # 권한 없는 문서의 그림은 제외
            continue
        out.append({**m, "score": round(float(sims[i]), 3), "same_scene": bool(sims[i] >= MATCH_MIN)})
        if len(out) >= top_k:
            break
    return out


# ── ③ 글자 읽기 (OCR) ───────────────────────────
def read_text(img: Image.Image) -> str:
    if "ocr" not in _state:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _state["ocr"] = RapidOCR()
        except Exception as e:                     # 설치 안 됨 / 서버 라이브러리 부족 → 건너뜀
            print(f"⚠ OCR 사용 불가 → 글자 읽기 생략: {e}")
            _state["ocr"] = None
    if _state["ocr"] is None:
        return ""
    try:
        res, _ = _state["ocr"](np.asarray(img.convert("RGB"))[:, :, ::-1])
        lines = []
        for r in (res or []):                      # 결과: [좌표, 글자, 점수] (버전에 따라 점수가 문자열)
            try:
                if float(r[2]) >= 0.35:            # 7세그먼트 글자는 점수가 낮게 나옴 → 조금 낮춤 (뒤에서 매뉴얼 문구와 대조)
                    lines.append(str(r[1]))
            except (TypeError, ValueError, IndexError):
                continue
        return re.sub(r"\s+", " ", " ".join(lines)).strip()[:200]
    except Exception as e:
        print(f"⚠ OCR 실패: {e}")
        return ""


# ── 전체 ────────────────────────────────────────
def analyze_photo(data: bytes, allowed_manuals: set) -> dict:
    img = Image.open(io.BytesIO(data))
    img.load()
    if max(img.size) > 1600:                       # 큰 사진은 줄여서 처리 (속도)
        img.thumbnail((1600, 1600))
    vec = embed_image(img)
    kind = classify_type(vec)
    text = read_text(img)
    matches = match_figures(vec, allowed_manuals)
    return {**kind, "text": text, "matches": matches,
            "search_hint": " ".join(x for x in [text, PHOTO_TYPES[kind["type"]][2]] if x)}


def warmup():
    """서버 시작 시 백그라운드로 모델 미리 불러오기 (첫 사진 질문이 느리지 않도록)
    벡터 파일이 없으면 서버가 직접 만듦 (처음 한 번, 몇 분) → Railway Volume 에 저장"""
    try:
        _session()
        d = server_index_dir()
        if d and not type_vec_path().exists():
            from step7_build_image_index import build_all
            build_all(d)
            reload_index()
        _figure_index()
        _type_vectors()
        print("✓ 이미지 AI 준비 완료")
    except Exception as e:
        print(f"⚠ 이미지 AI 준비 실패 (사진 분석만 꺼짐): {e}")