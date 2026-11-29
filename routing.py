"""
AI 티켓 이관(라우팅)
- 이관 AI가 있으면: 허깅페이스 e5 문장 모델 + 직접 학습한 로지스틱 회귀(router_model.py)가
  이관 확률·담당 팀·긴급 확률을 예측 → 이관 여부·우선순위 결정
- 아직 학습 전이면: 기존 규칙 계산으로 동작
- 안전장치: 매뉴얼에서 못 찾음 / 답변 AI가 기술 확인 필요로 판단한 경우는 항상 이관
"""

TEAM_BY_CATEGORY = {"에러·고장": "R&D", "A/S·부품": "A/S", "사용법": "기술지원", "기타": "기술지원"}
URGENCY_SCORE = {"높음": 60, "보통": 35, "낮음": 10}


def ai_predict(text: str):
    """이관 AI 예측 (모델 준비 전이면 None)"""
    try:
        import router_model
        return router_model.predict(text) if router_model.available() else None
    except Exception as e:
        print(f"⚠ 이관 AI 예측 실패 → 규칙 사용: {e}")
        return None


def route(intent: dict, found: bool, gemini_escalate: bool, escalate_reason: str = "", ai: dict = None) -> dict:
    """챗봇 답변 직후 호출 → 이관 여부·담당 팀·우선순위·이유"""
    cat, urg = intent["category"], intent["urgency"]
    reasons = []
    if ai and ai["escalate"]:
        reasons.append(f"이관 AI 판단: 담당자 확인 필요 (확률 {ai['p_escalate']:.0%})")
    if gemini_escalate:
        reasons.append(escalate_reason or "답변 AI: 기술 확인 필요")
    if not found:
        reasons.append("매뉴얼에서 해결 방법을 찾지 못함")
    if not ai and urg == "높음" and cat in ("에러·고장", "A/S·부품"):
        reasons.append(f"긴급 {cat} 문의 (분류 모델)")

    if ai:
        score = 55 * ai["p_escalate"] + 35 * ai["p_urgent"]
        score += 10 if urg == "높음" else 0
        score += 10 if gemini_escalate or not found else 0
        team, router = ai["team"], "e5 + 로지스틱 회귀"
    else:
        score = URGENCY_SCORE.get(urg, 20) + (20 if gemini_escalate else 0) + (10 if not found else 0)
        score += 10 if cat in ("에러·고장", "A/S·부품") else 0
        team, router = TEAM_BY_CATEGORY.get(cat, "기술지원"), "규칙"
    return {
        "auto_escalate": bool(reasons),
        "escalate_reasons": reasons,
        "team": team,
        "priority": int(min(100, round(score))),
        "p_escalate": ai["p_escalate"] if ai else None,
        "router": router,
    }
