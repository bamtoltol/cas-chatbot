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
        rows = _get(f"{SUPABASE_URL}/rest/v1/profiles?id=eq.{uid}&select=role,active,name", token)
        prof = rows[0] if rows else {}
        role = prof.get("role") or "User"
        if prof.get("active") is False:
            role = "User"                                              # 비활성(퇴사) → 일반 권한
        out = {"role": role, "user_id": uid, "name": prof.get("name"), "verified": True}
    except Exception as e:
        print(f"⚠ 권한 확인 실패 → User 처리: {e}")
        out = guest
    _cache[token] = (time.time() + CACHE_SEC, out)
    return out
