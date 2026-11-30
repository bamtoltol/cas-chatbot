"""
문서 저장 위치 관리
- 공개 문서(한글 사용자 매뉴얼): GitHub 저장소 안  → data/manual_catalog.csv, manuals/, data/index/
- 내부 문서(트러블슈팅 가이드 등): GitHub 에 올리지 않음 → PRIVATE_DIR (Railway Volume, 예: /data)
    PRIVATE_DIR/catalog.csv, PRIVATE_DIR/manuals/, PRIVATE_DIR/index/, PRIVATE_DIR/figure_images/
  관리자 업로드(/admin)로만 추가되고, 서버가 직접 변환함
"""
import csv
import hashlib
import hmac
import os
import time
from pathlib import Path

BASE = Path(__file__).parent
PUBLIC_CATALOG = BASE / "data" / "manual_catalog.csv"
PUBLIC_INDEX = BASE / "data" / "index"
PRIVATE_DIR = Path(os.getenv("PRIVATE_DIR")) if os.getenv("PRIVATE_DIR") else None
FIELDS = ["manual_id", "product", "region", "models", "language", "manual_name", "pdf_path", "min_role", "doc_type"]


def private_catalog() -> Path | None:
    return PRIVATE_DIR / "catalog.csv" if PRIVATE_DIR else None


def catalog_rows() -> list[dict]:
    """공개 + 내부 문서 목록 (순서 고정: 공개 먼저)"""
    rows = []
    for path, private in ((PUBLIC_CATALOG, False), (private_catalog(), True)):
        if path and path.exists():
            with open(path, encoding="utf-8-sig") as f:
                rows += [dict(r, _private=private) for r in csv.DictReader(f)]
    return rows


def row_of(manual_id: str) -> dict:
    for r in catalog_rows():
        if r["manual_id"] == manual_id:
            return r
    raise FileNotFoundError(f"catalog에 없는 매뉴얼: {manual_id}")


def doc_type(manual_id: str) -> str:
    """문서 유형: user(사용자 매뉴얼) / service(서비스 매뉴얼) / function(기능 매뉴얼) / protocol(프로토콜 문서)"""
    try:
        return row_of(manual_id).get("doc_type") or "user"
    except FileNotFoundError:
        return "user"


def is_private(manual_id: str) -> bool:
    try:
        return row_of(manual_id)["_private"]
    except FileNotFoundError:
        return False


def root(manual_id: str) -> Path:
    return PRIVATE_DIR if is_private(manual_id) else BASE


def pdf_path(manual_id: str) -> Path:
    return root(manual_id) / row_of(manual_id)["pdf_path"]


def index_dir(manual_id: str) -> Path:
    return PRIVATE_DIR / "index" if is_private(manual_id) else PUBLIC_INDEX


def figure_dir(manual_id: str) -> Path:
    return root(manual_id) / ("figure_images" if is_private(manual_id) else "data/figure_images") / manual_id


def page_dir(manual_id: str) -> Path:
    return root(manual_id) / ("page_images" if is_private(manual_id) else "data/page_images") / manual_id


# ── 내부 문서 그림 주소 서명 ─────────────────────
# <img src> 는 로그인 정보를 보낼 수 없어서, 볼 권한이 있는 사람에게만 서명된 주소를 줌 (1시간 유효)
_KEY = (os.getenv("IMAGE_SIGN_KEY") or os.getenv("ADMIN_TOKEN") or "").encode()


def sign(path: str, ttl: int = 3600) -> str:
    exp = int(time.time()) + ttl
    sig = hmac.new(_KEY, f"{path}|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return f"exp={exp}&sig={sig}"


def verify(path: str, exp: int | None, sig: str | None) -> bool:
    if not (_KEY and exp and sig) or exp < time.time():
        return False
    good = hmac.new(_KEY, f"{path}|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(good, sig)
