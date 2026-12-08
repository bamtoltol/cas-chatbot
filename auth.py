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
LAST_ERROR = {"msg": "", "at": 0.0}   # 진단용 (비밀값 없음)


def _get(url: str, token: str):
    # lovable.cloud 앞단이 파이썬 기본 User-Agent(Python-urllib)를 403 으로 막음 → 일반 UA·Accept 지정
    req = urllib.request.Request(url, headers={
        "apikey": SUPABASE_ANON_KEY, "Authorization": f"Bearer {token}",
        "User-Agent": "Mozilla/5.0 (compatible; cas-chatbot-server/1.0)", "Accept": "application/json"})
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
        where = getattr(e, "url", "") or ""
        LAST_ERROR.update(msg=f"{type(e).__name__}: {str(e)[:120]} {where.split('?')[0][-40:]}", at=time.time())
        _cache[token] = (time.time() + 5, guest)                       # 일시 오류는 5초만 기억 (곧 다시 확인)
        return guest
    _cache[token] = (time.time() + CACHE_SEC, out)
    return out


def diagnose(authorization: str | None) -> dict:
    """진단: 토큰으로 판단한 권한 + 서버 설정 상태 (비밀값은 내보내지 않음)"""
    from urllib.parse import urlparse
    who = resolve_role(authorization)
    return {"role": who["role"], "verified": who["verified"], "name": who.get("name"),
            "token_sent": bool(authorization and authorization.lower().startswith("bearer ")),
            "supabase_host": urlparse(SUPABASE_URL).netloc if SUPABASE_URL else "", "anon_key_set": bool(SUPABASE_ANON_KEY),
            "last_error": LAST_ERROR["msg"], "last_error_age_s": round(time.time() - LAST_ERROR["at"]) if LAST_ERROR["at"] else None}
