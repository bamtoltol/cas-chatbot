# fix15 지금 할 일 (PC에서는 설치·변환 없음)

1. 압축을 풀고, 안의 cas-chatbot 폴더 '안의 파일 전부'를
   D:\00_JINA\project\CAS_chatbot\cas-chatbot 에 붙여넣기 → 덮어쓰기
   (트러블슈팅 가이드 PDF는 넣지 않기)

2. VS Code 터미널에서 확인만
   git status
   → 캡처해서 Claude에게 보내기 (가이드 파일이 없는지 확인 후 올림)

3. GitHub 올리기 (확인 받은 뒤)
   Source Control → 메시지 'fix15 사진 분석 AI·내부 문서 관리' → Commit → Sync

4. Railway가 자동 배포 → 서버가 처음 켜질 때 그림 변환을 스스로 함 (5~10분)
   진행 확인: https://web-production-0b21492b.up.railway.app/admin
   → 관리자 비밀번호 입력 → '사진 분석 AI 상태'에 그림 벡터 개수가 나오면 완료

5. 같은 /admin 페이지에서 트러블슈팅 가이드 PDF 올리기 (공개 범위: Partner 이상)

6. Lovable 프롬프트: lovable_prompt_ai_routing.md → lovable_prompt_photo_ai.md

※ PC 파이썬이 3.15라 이미지 모델(onnxruntime)이 설치되지 않음 → 변환은 서버(파이썬 3.13)가 담당
