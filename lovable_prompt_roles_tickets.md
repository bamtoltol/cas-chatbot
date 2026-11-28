# Lovable 프롬프트 — 권한 계정 + 티켓 + 통계 대시보드 (한 번에 붙여넣기)

```
Lovable Cloud(Supabase)로 아래 기능을 추가해줘. 회원가입 화면은 만들지 마.
기존 챗봇 화면, AI 답변 카드, /chat 호출 방식은 그대로 유지해.

━━━━━━━━━━━━━━━━━━━━━━━━━━
[1] 권한 계정
━━━━━━━━━━━━━━━━━━━━━━━━━━
1-1. 테이블 profiles
  - id (uuid, auth.users.id 참조, PK), email, name, org(소속/대리점명),
    role ('User' | 'Partner' | 'R&D', 기본 'User'), active (boolean, 기본 true), created_at
  - security definer 함수 public.is_rnd() : 로그인 사용자가 role='R&D' 이고 active=true 인지 반환
  - RLS: 본인은 자기 행 조회 가능 / is_rnd() 는 전체 조회·수정 가능 / 본인이 자기 role·active 변경 금지

1-2. 로그인으로 권한 변경
  - 기본 상태는 로그인 없이 'User'.
  - 우측 상단 권한 메뉴(User / Partner / R&D)에서 Partner 또는 R&D 를 누르면 이메일·비밀번호 로그인 모달.
  - 로그인 후 profiles 확인:
      active=false → "비활성화된 계정입니다" 표시 후 로그아웃, User 유지
      선택한 권한보다 profiles.role 이 낮으면 → "해당 권한이 없는 계정입니다" 표시 후 로그아웃
      통과 → 권한 배지를 profiles.role 로 바꾸고 이름 표시
  - 메뉴에서 User 선택 또는 '로그아웃' → User 로 복귀.
  - 권한은 항상 로그인한 profiles.role 기준 (화면 선택값을 믿지 않음).
  - 로그인 모달에 '비밀번호 찾기'(재설정 메일) 링크.

1-3. 챗봇 API 연동
  - /chat 호출 시 로그인 중이면 헤더 Authorization: Bearer <supabase access_token> 추가 (body 의 role 은 참고용).
  - 응답의 category, urgency 를 답변 카드 위 작은 배지로 표시 (예: "사용법 · 긴급도 낮음", 높음은 빨간색).
  - 기존 TroubleshootingReply(트러블슈팅 가이드 카드)는 Partner·R&D 에게만 표시, User 에게는 숨김.

1-4. R&D 전용 '계정 관리' 페이지 (/admin/users)
  - 목록: 이름, 이메일, 소속, 권한, 상태(활성/비활성), 검색·권한 필터
  - 계정 추가: 이메일·이름·소속·권한·임시 비밀번호 → Edge Function(service role, 호출자가 is_rnd() 인지 검사)으로 사용자 생성 + profiles 생성
  - 권한 변경 드롭다운, 활성/비활성 토글 (퇴사자는 삭제하지 않고 비활성화), 비밀번호 재설정 메일 발송 버튼
  - 자기 자신은 비활성화·권한 하향 불가

1-5. 첫 R&D 관리자 계정을 내가 직접 만들 수 있게 방법(SQL)을 알려줘.

━━━━━━━━━━━━━━━━━━━━━━━━━━
[2] 티켓 이관 (기술문의 접수)
━━━━━━━━━━━━━━━━━━━━━━━━━━
2-1. 테이블 tickets
  - id (uuid), ticket_no (text, 'CAS-YYYYMMDD-0001' 날짜별 순번, 트리거로 자동 생성)
  - created_by (uuid, null 가능), requester_name, requester_contact, requester_org
  - product, model, country, firmware, revision
  - question, ai_answer, ai_found (boolean), escalate_reason
  - category ('사용법'|'에러·고장'|'A/S·부품'|'기타'), urgency ('높음'|'보통'|'낮음')
  - status ('접수'|'처리중'|'완료', 기본 '접수'), assignee (uuid, null 가능), rnd_note
  - created_at, updated_at, completed_at (완료로 바뀔 때 자동 기록)
  - RLS: insert 누구나(로그인 시 created_by=auth.uid()) /
         select: 본인 작성분, Partner 는 같은 org, is_rnd() 전체 / update: is_rnd() 만

2-2. 접수 흐름
  - /chat 응답의 escalate=true 이거나 답변 아래 '기술문의 접수' 버튼 → 접수 폼.
  - 제품 정보·질문·AI 답변·category·urgency·escalate_reason 은 마지막 /chat 응답으로 자동 채움,
    이름·연락처·소속만 입력 (로그인 중이면 profiles 로 자동 입력).
  - 저장 후 "접수되었습니다. 접수번호 CAS-20261129-0001" 표시.

2-3. '내 문의' 페이지 (/tickets)
  - 로그인 사용자: 볼 수 있는 티켓 목록 (번호, 날짜, 모델, 유형, 긴급도, 상태)
  - 비로그인: 접수번호 + 연락처로 상태 조회 (security definer 함수 get_ticket_status(no, contact))

2-4. R&D 전용 '티켓 보드' (/admin/tickets)
  - 접수 / 처리중 / 완료 3열 칸반, 긴급도 높음은 빨간 테두리 + 맨 위, 유형·모델 필터
  - 카드 상세: 질문, AI 답변, 제품 정보 / 상태 변경, 담당자 지정(R&D 목록), 처리 메모 저장

━━━━━━━━━━━━━━━━━━━━━━━━━━
[3] 통계 대시보드
━━━━━━━━━━━━━━━━━━━━━━━━━━
3-1. 테이블 chat_logs (챗봇 질문마다 1행)
  - id, created_at, user_id(null 가능), role, product, model, country,
    question, category, urgency, found, escalate, model_used, elapsed_ms
  - /chat 응답을 받을 때마다 저장
  - RLS: insert 누구나 / select 는 is_rnd() 만

3-2. R&D 전용 '통계' 페이지 (/admin/dashboard), recharts, 기간 필터(오늘/7일/30일)
  - 숫자 카드: 총 문의 수, 자동 해결률(found 비율), 기술문의 이관률(escalate 비율),
    평균 응답시간(초), 미처리 티켓 수
  - 유형별 문의 수(막대), 긴급도 비율(도넛), 일별 문의 추이(선),
    모델별 문의 수(막대), 권한별 문의 수
  - 티켓 상태별 수, 평균 처리 시간(created_at → completed_at)
  - 최근 '긴급도 높음' 문의 10건

━━━━━━━━━━━━━━━━━━━━━━━━━━
[4] 메뉴와 접근 제한
━━━━━━━━━━━━━━━━━━━━━━━━━━
  - User/Partner 헤더: '내 문의'
  - R&D 헤더: '통계' · '티켓 보드' · '계정 관리'
  - /admin/* 는 is_rnd() 가 아니면 메인으로 이동
  - 마지막에 Railway 서버에 넣을 SUPABASE_URL 과 anon(publishable) 키가 어디 있는지 알려줘.
```

### 붙여넣은 뒤
1. Lovable이 알려주는 SQL로 내 R&D 계정 만들기 → R&D 로그인 → 계정 관리에서 Partner 테스트 계정 추가
2. Railway Variables에 `SUPABASE_URL`, `SUPABASE_ANON_KEY` 추가 (백엔드 fix12 배포 후)
