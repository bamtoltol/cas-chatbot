```
제품군·모델 목록을 서버에서 받아오도록 바꿔줘.

1. 페이지가 열릴 때 GET https://web-production-0b21492b.up.railway.app/products 를 호출해.
   응답 형식: { "Label Scale": ["CL5000", "CL5200N", ...], "Simple Weight Scale": ["SW-II", ...] }
   - 객체의 키 순서가 제품군 순서, 배열 순서가 모델 순서야. 순서를 바꾸지 말고 그대로 보여줘.
2. 왼쪽 Product 선택창과 Model 선택창을 이 응답으로 채워. 
   지금 코드에 하드코딩된 PRODUCTS, MODELS 는 서버 호출이 실패했을 때만 쓰는 예비값으로 남겨둬.
3. 서버 응답은 5분 동안 캐시해도 돼.
4. R&D 헤더 메뉴 맨 끝에 '서버 관리' 링크를 추가해서
   https://web-production-0b21492b.up.railway.app/admin 을 새 탭으로 열어줘 (R&D 로그인 상태에서만 보이게).
```
