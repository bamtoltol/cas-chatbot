"""
로그인 권한 확인 (Supabase)
- 화면(Lovable)이 로그인한 사용자의 access token 을 'Authorization: Bearer <토큰>' 으로 보냄
- 서버가 Supabase에 토큰을 확인하고 profiles 표에서 role·active 를 읽음
- 토큰이 없거나, 틀리거나, 비활성(퇴사) 계정이면 → User 권한
  (화면이 보낸 role 값은 믿지 않음: 누구나 바꿔 보낼 수 있으므로)
"""
import json
import os
import time
import urllib.request

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
CACHE_SEC = 60
_cache = {}   # token → (만료시각, 결과)


def _get(url: str, token: str):
    req = urllib.request.Request(url, headers={
        "apikey": SUPABASE_ANON_KEY, "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def resolve_role(authorization: str | None) -> dict:
    """반환: {"role": "User"|"Partner"|"R&D", "user_id", "name", "verified": bool}"""
    guest = {"role": "User", "user_id": None, "name": None, "verified": False}
    if not authorization or not authorization.lower().startswith("bearer "):
        return guest
    token = authorization[7:].strip()
    if not (SUPABASE_URL and SUPABASE_ANON_KEY and token):
        return guest
    hit = _cache.get(token)
    if hit and hit[0] > time.time():
        return hit[1]
    try:
        user = _get(f"{SUPABASE_URL}/auth/v1/user", token)          # 토큰 진짜인지 확인
        uid = user["id"]
        # 권한은 user_roles 표 (12/8 계정 편집·삭제 작업 때 profiles.role 에서 옮겨짐), 이름·활성은 profiles
        rows = _get(f"{SUPABASE_URL}/rest/v1/profiles?id=eq.{uid}&select=*", token)
        prof = rows[0] if rows else {}
        role = prof.get("role")                                        # 예전 구조 호환
        if not role:
            try:
                rr = _get(f"{SUPABASE_URL}/rest/v1/user_roles?user_id=eq.{uid}&select=role", token)
                order = {"User": 0, "Partner": 1, "R&D": 2}
                roles = [r.get("role") for r in rr if r.get("role") in order]
                role = max(roles, key=order.get) if roles else None
            except Exception as e:
                print(f"⚠ user_roles 조회 실패: {e}")
        role = role or "User"
        if prof.get("active") is False:
            role = "User"                                              # 비활성(퇴사) → 일반 권한
        out = {"role": role, "user_id": uid, "name": prof.get("name"), "verified": True}
    except Exception as e:
        print(f"⚠ 권한 확인 실패 → User 처리: {e}")
        _cache[token] = (time.time() + 5, guest)                       # 일시 오류는 5초만 기억 (곧 다시 확인)
        return guest
    _cache[token] = (time.time() + CACHE_SEC, out)
    return out
