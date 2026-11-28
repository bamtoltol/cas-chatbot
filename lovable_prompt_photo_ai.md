# Lovable 프롬프트 — 사진 분석 AI 연결 (fix13 서버 배포 후)

```
챗봇 서버에 사진 분석 AI(CLIP 이미지 벡터 + OCR)가 추가됐어. 화면을 연결해줘.

[1] 사진 보내기
- 왼쪽 'Photos / Videos'에서 고른 사진(이미지만, 최대 3장)을 /chat 요청 body 의 images 배열로 보내줘.
  · 브라우저에서 긴 변 1600px 이하 JPEG(품질 0.85)로 줄인 뒤 "data:image/jpeg;base64,..." 문자열로
  · 동영상은 서버로 보내지 말고 지금처럼 티켓 첨부용으로만 유지
- 질문 없이 사진만 올려도 전송 가능하게 (질문 칸이 비면 서버가 알아서 처리)
- 보낸 사진은 내 질문 말풍선 안에 작은 썸네일로 표시

[2] 사진 분석 결과 표시
- /chat 응답의 photo_analysis 배열 (사진마다):
  type, name(예: 메인보드·내부), conf(0~1), text(사진에서 읽은 글자), matches[{manual_id, fig_id, page, score, same_scene, image_url}]
- 답변 카드 위에 '사진 분석' 박스:
  · "사진 1: 메인보드·내부 (확률 87%)"
  · 읽은 글자가 있으면 "읽은 글자: ADM NOT IN CODE 01"
  · same_scene=true 인 첫 번째 match 가 있으면 "매뉴얼 속 같은 장면" 이라는 제목으로
    내 사진 썸네일과 match.image_url 이미지를 나란히 보여주고 "유사도 91%" 표시
- 처리 중 표시는 사진이 있으면 "사진 분석 중..." → "답변 작성 중..." 순서로

[3] 티켓 첨부
- 기술문의 접수 시 첨부 사진·동영상을 Supabase Storage 비공개 버킷 'ticket-attachments' 에 저장하고
  tickets 에 attachments(text[]: 파일 경로), photo_analysis(jsonb) 컬럼 추가해서 함께 저장
- 버킷 RLS: 업로드는 누구나, 조회는 티켓을 볼 수 있는 사람(본인 / 같은 org Partner / R&D)만 — signed URL 로 표시
- 티켓 상세에 '첨부 사진' 갤러리 + 사진 분석 결과(종류, 읽은 글자, 같은 장면) 표시

[4] chat_logs 에 has_photo(boolean), photo_type(text) 컬럼 추가해서 저장하고,
    통계 대시보드에 '사진 첨부 문의 수'와 '사진 종류별 건수' 막대그래프 추가
```
