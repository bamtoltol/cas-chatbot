# Lovable 프롬프트 — AI 티켓 이관 표시 (fix13 서버 배포 후)

```
챗봇 서버가 이관 판단 결과를 함께 보내줘. 화면을 연결해줘.

[1] /chat 응답에 새로 오는 값
- category, urgency (분류 모델), auto_escalate (이관 판단), escalate_reasons (이유 목록),
  team ('R&D' | 'A/S' | '기술지원'), priority (0~100)
- 답변 카드 위 배지: "에러·고장 · 긴급도 높음 · 담당 R&D"
- auto_escalate=true 이면 답변 카드 아래 노란 안내 박스 + '기술문의 접수' 버튼 강조:
  "기술지원팀 확인이 필요한 문의입니다" + escalate_reasons 를 • 목록으로
- chat_logs 에 team, priority, auto_escalate 컬럼 추가해서 함께 저장

[2] tickets 테이블 컬럼 추가: team, priority(int), auto_escalate(boolean), escalate_reasons(text[]), ai_correct(boolean, null 가능)
- 접수할 때 마지막 /chat 응답 값으로 저장

[3] 티켓 보드 (R&D)
- 각 열 안에서 priority 높은 순 정렬 (같으면 오래된 순)
- 카드에 priority 배지(70 이상 빨강, 40 이상 주황, 나머지 회색)와 담당 팀 배지
- 상단 필터에 '담당 팀'(전체/R&D/A/S/기술지원)
- 상세에 '이관 판단' 섹션: 이유 목록 + "AI 판단이 맞았나요?" (맞음/틀림 라디오 → ai_correct 저장)

[4] 통계 대시보드
- 자동 이관 비율, 담당 팀별 티켓 수, 평균 priority
- 'AI 이관 정확도' 카드: ai_correct 가 입력된 티켓 중 '맞음' 비율
```
