"""
AI 티켓 이관(라우팅)
① 이관 판단  : Gemini 판단(escalate) + 분류 모델(긴급도) + 매뉴얼에서 못 찾음 → 최종 이관 여부
② 담당 배정  : 분류 모델 유형 → 담당 팀
③ 우선순위   : 긴급도·이관 사유·분류 확신도 → 0~100 점수 (티켓 보드 정렬)
※ 이관 판단에 LLM을 따로 호출하지 않음(규칙 계산). 이후 '이관 예측 모델(로지스틱 회귀)'로 교체 예정
"""

TEAM_BY_CATEGORY = {"에러·고장": "R&D", "A/S·부품": "A/S", "사용법": "기술지원", "기타": "기술지원"}
URGENCY_SCORE = {"높음": 60, "보통": 35, "낮음": 10}


def route(intent: dict, found: bool, gemini_escalate: bool, escalate_reason: str = "") -> dict:
    """챗봇 답변 직후 호출 → 이관 여부·담당 팀·우선순위·이유"""
    cat, urg = intent["category"], intent["urgency"]
    reasons = []
    if gemini_escalate:
        reasons.append(escalate_reason or "AI 답변: 기술 확인 필요")
    if not found:
        reasons.append("매뉴얼에서 해결 방법을 찾지 못함")
    if urg == "높음" and cat in ("에러·고장", "A/S·부품"):
        reasons.append(f"긴급 {cat} 문의 (분류 모델)")
    escalate = bool(reasons)

    score = URGENCY_SCORE.get(urg, 20)
    score += 20 if gemini_escalate else 0
    score += 10 if not found else 0
    score += 10 if cat in ("에러·고장", "A/S·부품") else 0
    if intent.get("category_conf", 1) < 0.5:
        score += 5                    # 분류가 애매함 → 사람이 빨리 보도록
    return {
        "auto_escalate": escalate,
        "escalate_reasons": reasons,
        "team": TEAM_BY_CATEGORY.get(cat, "기술지원"),
        "priority": min(100, score),
    }
