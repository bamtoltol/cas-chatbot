"""
알림 메일 (기술문의 접수 확인 · 상태 변경 · 담당자 답변)
- 설정은 서버 관리 화면 '알림 메일' 탭에서 입력 → PRIVATE_DIR/mail_settings.json (GitHub 에 올리지 않음)
  발송 방식: Brevo(HTTPS API, 기본) / SMTP — Railway Hobby 요금제는 SMTP 포트(25·465·587)가 막혀 있어 Brevo 사용
  보내는 주소, Brevo API 키 또는 SMTP 서버·아이디·비밀번호(화면에 다시 보이지 않음), 진행 상황 링크 주소
- 화면(Lovable)은 티켓이 접수되거나 상태·담당자 답변이 바뀌면 POST /notify/ticket 를 부름
  → 헤더 x-notify-token 이 설정의 '연동 키'와 같을 때만 보냄 (아무나 메일 발송에 쓰지 못하게)
"""
import html
import json
import secrets
import smtplib
import ssl
import threading
from email.message import EmailMessage
from email.utils import formataddr

import storage

DEFAULTS = {"enabled": False, "method": "brevo", "api_key": "",
            "from_addr": "jina@globalcas.com", "from_name": "CAS Scale Assistant",
            "host": "smtp.office365.com", "port": 587, "security": "starttls", "username": "jina@globalcas.com",
            "password": "", "status_url": "https://cas-support.lovable.app/inquiry/{ticket}?key={key}",
            "notify_token": ""}
_lock = threading.Lock()


def _path():
    return storage.PRIVATE_DIR / "mail_settings.json" if storage.PRIVATE_DIR else None


def load() -> dict:
    p = _path()
    data = dict(DEFAULTS)
    if p and p.exists():
        try:
            data.update(json.loads(p.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"⚠ 메일 설정 읽기 실패: {e}")
    if not data.get("notify_token") and p:
        data["notify_token"] = secrets.token_urlsafe(24)
        _write(data)
    return data


def _write(data: dict):
    p = _path()
    if not p:
        raise RuntimeError("PRIVATE_DIR(Railway Volume)이 없어 저장할 수 없습니다.")
    with _lock:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def public_settings() -> dict:
    """관리 화면용: 비밀번호는 빼고 '입력됨' 여부만"""
    d = load()
    out = {k: v for k, v in d.items() if k not in ("password", "api_key")}
    out["has_password"] = bool(d.get("password"))
    out["has_api_key"] = bool(d.get("api_key"))
    return out


def save(new: dict) -> dict:
    d = load()
    for k in ("enabled", "method", "from_addr", "from_name", "host", "port", "security", "username", "status_url"):
        if k in new and new[k] is not None:
            d[k] = new[k]
    if new.get("password"):                 # 비워 두면 기존 비밀번호 유지
        d["password"] = new["password"]
    if new.get("api_key"):                  # 비워 두면 기존 API 키 유지
        d["api_key"] = new["api_key"].strip()
    if new.get("clear_password"):
        d["password"] = ""
    if new.get("new_token"):
        d["notify_token"] = secrets.token_urlsafe(24)
    d["port"] = int(d.get("port") or 587)
    _write(d)
    return public_settings()


def send(to: str, subject: str, text: str, html_body: str, settings: dict | None = None):
    s = settings or load()
    if s.get("method", "brevo") == "brevo":
        return send_brevo(to, subject, text, html_body, s)
    if not s.get("password"):
        raise RuntimeError("메일 비밀번호가 입력되지 않았습니다.")
    msg = EmailMessage()
    msg["From"] = formataddr((s.get("from_name") or "", s["from_addr"]))
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(text)
    msg.add_alternative(html_body, subtype="html")
    ctx = ssl.create_default_context()
    port = int(s.get("port") or 587)
    if s.get("security") == "ssl":
        with smtplib.SMTP_SSL(s["host"], port, context=ctx, timeout=20) as smtp:
            smtp.login(s.get("username") or s["from_addr"], s["password"])
            smtp.send_message(msg)
    else:
        with smtplib.SMTP(s["host"], port, timeout=20) as smtp:
            smtp.ehlo()
            if s.get("security", "starttls") == "starttls":
                smtp.starttls(context=ctx)
                smtp.ehlo()
            smtp.login(s.get("username") or s["from_addr"], s["password"])
            smtp.send_message(msg)


class BrevoError(Exception):
    pass


def send_brevo(to, subject, text, html_body, s):
    """Brevo 메일 API (HTTPS) — Railway Hobby 요금제는 SMTP 포트가 막혀 있어 이 방식으로 보냄"""
    import urllib.error
    import urllib.request
    if not s.get("api_key"):
        raise BrevoError("Brevo API 키가 입력되지 않았습니다.")
    body = json.dumps({"sender": {"name": s.get("from_name") or "CAS Scale Assistant", "email": s["from_addr"]},
                       "to": [{"email": to}], "subject": subject, "htmlContent": html_body,
                       "textContent": text}).encode("utf-8")
    req = urllib.request.Request("https://api.brevo.com/v3/smtp/email", data=body, method="POST",
                                 headers={"api-key": s["api_key"], "Content-Type": "application/json",
                                          "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raise BrevoError(f"Brevo {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}")


def explain(e: Exception) -> str:
    """SMTP 오류 → 사람이 읽을 안내"""
    t = str(e)
    if isinstance(e, BrevoError):
        if "401" in t or "unauthorized" in t.lower() or "Key not found" in t:
            return "Brevo API 키가 맞지 않습니다. Brevo의 SMTP & API 메뉴에서 만든 API 키(xkeysib-…)를 다시 넣어 주세요. (원문: " + t[:160] + ")"
        if "sender" in t.lower() and ("valid" in t.lower() or "not" in t.lower()):
            return ("보내는 주소가 Brevo 에서 인증되지 않았습니다. Brevo > Senders 에 보내는 주소를 추가하고 "
                    "그 메일함에 온 인증 링크를 눌러 주세요. (원문: " + t[:160] + ")")
        if "not yet activated" in t.lower() or "account" in t.lower() and "activ" in t.lower():
            return "Brevo 계정이 아직 활성화되지 않았습니다. Brevo 가입 확인 메일·계정 정보 입력을 마쳐 주세요. (원문: " + t[:160] + ")"
        return t[:300]
    if "SmtpClientAuthentication is disabled" in t or "5.7.139" in t:
        return ("Microsoft 365 에서 이 계정의 'SMTP 인증'이 꺼져 있습니다. 전산팀에 이 메일 계정의 "
                "SMTP AUTH(인증된 SMTP) 사용을 켜 달라고 요청해 주세요. (원문: " + t[:160] + ")")
    if "535" in t or "Authentication unsuccessful" in t:
        return ("로그인 실패: 아이디·비밀번호를 확인해 주세요. 2단계 인증을 쓰는 계정이면 일반 비밀번호 대신 "
                "'앱 비밀번호'가 필요할 수 있습니다. (원문: " + t[:160] + ")")
    if "timed out" in t.lower() or "Connection refused" in t:
        return "메일 서버에 연결하지 못했습니다. 서버 주소·포트를 확인해 주세요. (원문: " + t[:160] + ")"
    return t[:300]


STATUS_KO = {"open": "접수", "received": "접수", "in_progress": "처리중", "processing": "처리중", "done": "완료",
             "closed": "완료", "resolved": "완료"}
STATUS_EN = {"open": "Received", "received": "Received", "in_progress": "In progress", "processing": "In progress",
             "done": "Completed", "closed": "Completed", "resolved": "Completed"}


def build(event: str, t: dict, lang: str, status_url: str) -> tuple[str, str, str]:
    """event: created / status / reply → (제목, 글, HTML)"""
    ko = lang != "en"
    no = t.get("ticket_no") or ""
    st_raw = (t.get("status") or "").strip()
    st = (STATUS_KO if ko else STATUS_EN).get(st_raw.lower().replace(" ", "_"), st_raw)
    link = (status_url or "").replace("{ticket}", str(t.get("ticket_id") or no)).replace("{key}", str(t.get("view_key") or ""))
    rows = [("접수번호" if ko else "Ticket", no),
            ("제품 · 모델" if ko else "Product · model", " · ".join(x for x in (t.get("product"), t.get("model")) if x)),
            ("국가" if ko else "Country", t.get("country") or ""),
            ("문의 내용" if ko else "Your question", t.get("question") or ""),
            ("추가 설명" if ko else "Additional details", t.get("user_note") or ""),
            ("상태" if ko else "Status", st)]
    if event == "created":
        subject = f"[CAS 기술지원] 문의가 접수되었어요 ({no})" if ko else f"[CAS Support] We received your inquiry ({no})"
        lead = ("기술문의가 접수되었어요. 담당자가 확인한 뒤 이 메일로 진행 상황을 알려 드릴게요." if ko else
                "We received your technical inquiry. We'll email you as it moves forward.")
    elif event == "reply":
        subject = f"[CAS 기술지원] 담당자 답변이 등록되었어요 ({no})" if ko else f"[CAS Support] New reply on your inquiry ({no})"
        lead = "문의에 담당자 답변이 등록되었어요." if ko else "Our team replied to your inquiry."
        rows.append(("담당자 답변" if ko else "Reply", t.get("staff_reply") or ""))
    else:
        subject = (f"[CAS 기술지원] 문의 상태가 '{st}'(으)로 바뀌었어요 ({no})" if ko else
                   f"[CAS Support] Your inquiry is now {st} ({no})")
        lead = f"문의 상태가 '{st}'(으)로 바뀌었어요." if ko else f"Your inquiry status changed to {st}."
        if t.get("staff_reply"):
            rows.append(("담당자 답변" if ko else "Reply", t["staff_reply"]))
    rows = [(k, v) for k, v in rows if str(v).strip()]
    btn = "진행 상황 보기" if ko else "View progress"
    foot = ("이 메일은 발신 전용입니다. 추가 문의는 챗봇에서 다시 접수해 주세요." if ko else
            "This is a send-only address. For more questions, please submit a new inquiry in the chatbot.")
    text = lead + "\n\n" + "\n".join(f"{k}: {v}" for k, v in rows) + (f"\n\n{btn}: {link}" if link else "") + "\n\n" + foot
    e = html.escape
    trs = "".join(f"<tr><td style='padding:6px 12px 6px 0;color:#555;white-space:nowrap;vertical-align:top'>{e(k)}</td>"
                  f"<td style='padding:6px 0;white-space:pre-wrap'>{e(str(v))}</td></tr>" for k, v in rows)
    a = (f"<p style='margin:20px 0'><a href='{e(link)}' style='background:#0b4ea2;color:#fff;padding:10px 18px;"
         f"border-radius:6px;text-decoration:none;font-weight:bold'>{e(btn)}</a></p>") if link else ""
    html_body = (f"<div style='font-family:Arial,\"Malgun Gothic\",sans-serif;font-size:14px;color:#222;max-width:560px'>"
                 f"<h2 style='color:#0b4ea2;font-size:18px'>CAS Scale Assistant</h2><p>{e(lead)}</p>"
                 f"<table style='border-collapse:collapse;font-size:14px'>{trs}</table>{a}"
                 f"<p style='color:#888;font-size:12px'>{e(foot)}</p></div>")
    return subject, text, html_body
