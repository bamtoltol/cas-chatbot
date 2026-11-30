"""
제품군·모델 목록 (서버 한 곳에서 관리 → Lovable 선택창·문서 폴더·매뉴얼 찾기에 공통 사용)
- 처음에는 data/products.json (GitHub) 을 사용
- 관리 페이지에서 저장하면 PRIVATE_DIR/products.json (Railway Volume) 에 저장
- 이름을 바꾸면 "옛 이름 → 새 이름" 을 기록해 두고, 옛 이름으로 적힌 문서도 계속 찾음
"""
import csv
import json
import os
from pathlib import Path

BASE = Path(__file__).parent
SEED = BASE / "data" / "products.json"


def _store() -> Path | None:
    d = os.getenv("PRIVATE_DIR")
    return Path(d) / "products.json" if d else None


def _load() -> dict:
    """{"products":[{"name":..., "models":[{"name":..., "hidden":bool}]}], "aliases":{"product":{}, "model":{제품: {옛: 새}}}}"""
    path = _store()
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    return {"products": [{"name": p, "models": [{"name": m, "hidden": False} for m in ms]} for p, ms in seed.items()],
            "aliases": {"product": {}, "model": {}}}


def visible() -> dict:
    """Lovable 선택창용: {제품군: [보이는 모델…]} (순서 유지)"""
    return {p["name"]: [m["name"] for m in p["models"] if not m.get("hidden")] for p in _load()["products"]}


def full() -> dict:
    """관리 페이지용: {제품군: [{name, hidden}…]}"""
    return {p["name"]: [{"name": m["name"], "hidden": bool(m.get("hidden"))} for m in p["models"]] for p in _load()["products"]}


def detect(question: str):
    """질문 속 제품군·모델명 찾기 (모델 선택 없이 문의하는 R&D 용).
    'pdn ecr 프로토콜' → ("Simple Weight Scale", "PDN"). 긴 이름부터 비교(CL5200N 이 CL5200 보다 먼저),
    영문·숫자에 붙어 있으면 다른 단어로 봄. 옛 이름(이름 변경 기록)도 인식. 못 찾으면 ("", "")"""
    import re
    q = question or ""
    d = _load()
    cands = []
    for p in d["products"]:
        for m in p["models"]:
            cands.append((m["name"], p["name"], m["name"]))
        for old, new in d["aliases"]["model"].get(p["name"], {}).items():
            cands.append((old, p["name"], _follow(d["aliases"]["model"][p["name"]], new)))
    cands.sort(key=lambda c: -len(c[0]))
    for key, prod, model in cands:
        parts = [re.escape(x) for x in re.split(r"[\s\-_/]+", key.strip()) if x]
        if not parts:
            continue
        pat = r"(?<![A-Za-z0-9])" + r"[\s\-_/]*".join(parts) + r"(?![A-Za-z0-9])"
        if re.search(pat, q, re.I):
            return prod, model
    for p in d["products"]:                     # 모델 없이 제품군 이름만 쓴 경우
        if p["name"].lower() in q.lower():
            return p["name"], ""
    return "", ""


def _follow(mapping: dict, name: str) -> str:
    seen = set()
    while name in mapping and name not in seen:      # 여러 번 바뀐 이름도 끝까지 따라감
        seen.add(name)
        name = mapping[name]
    return name


def current_product(name: str) -> str:
    return _follow(_load()["aliases"]["product"], name or "")


def current_model(product: str, name: str) -> str:
    d = _load()
    prod = _follow(d["aliases"]["product"], product or "")
    return _follow(d["aliases"]["model"].get(prod, {}), (name or "").strip())


def save(edited: list) -> dict:
    """관리 페이지 저장. edited = [{name, was, models:[{name, was, hidden}]}]
    → 목록·순서·숨김 저장 + 이름 변경 기록 + 내부 문서의 제품군·모델명 갱신"""
    path = _store()
    if not path:
        raise RuntimeError("PRIVATE_DIR 설정이 없어 저장할 수 없습니다.")
    data = _load()
    al_p, al_m = data["aliases"]["product"], data["aliases"]["model"]
    names = [p["name"].strip() for p in edited]
    if len(set(n.lower() for n in names)) != len(names) or not all(names):
        raise ValueError("제품군 이름이 비었거나 중복됩니다.")
    renamed_p, renamed_m = {}, {}
    products = []
    for p in edited:
        name, was = p["name"].strip(), (p.get("was") or "").strip()
        if was and was != name:
            al_p[was] = name
            renamed_p[was] = name
            if was in al_m:                                  # 모델 이름 기록도 새 제품군 이름 밑으로 이동
                al_m[name] = {**al_m.pop(was), **al_m.get(name, {})}
        models, seen = [], set()
        for m in p["models"]:
            mn, mw = m["name"].strip(), (m.get("was") or "").strip()
            if not mn or mn.lower() in seen:
                raise ValueError(f"{name}: 모델 이름이 비었거나 중복됩니다 ({mn}).")
            seen.add(mn.lower())
            if mw and mw != mn:
                al_m.setdefault(name, {})[mw] = mn
                renamed_m.setdefault(name, {})[mw] = mn
            models.append({"name": mn, "hidden": bool(m.get("hidden"))})
        products.append({"name": name, "models": models})
    data["products"] = products
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    changed = _update_private_catalog(renamed_p, renamed_m)
    msg = "저장했어요. Lovable 선택창에도 반영됩니다."
    if changed:
        msg += f" 내부 문서 {changed}개의 제품군·모델명도 함께 바꿨어요."
    return {"ok": True, "message": msg}


def _update_private_catalog(renamed_p: dict, renamed_m: dict) -> int:
    import storage
    cat = storage.private_catalog()
    if not cat or not cat.exists() or not (renamed_p or renamed_m):
        return 0
    with open(cat, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    changed = 0
    for r in rows:
        before = (r["product"], r["models"])
        r["product"] = renamed_p.get(r["product"], r["product"])
        mp = renamed_m.get(r["product"], {})
        r["models"] = ";".join(mp.get(m.strip(), m.strip()) for m in r["models"].split(";") if m.strip())
        changed += before != (r["product"], r["models"])
    with open(cat, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=storage.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in storage.FIELDS})
    return changed
