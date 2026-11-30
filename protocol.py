"""
프로토콜 문서(예: PDN ECR Protocol manual) 전용 처리
- 쪽마다 'ECR Type#6(Default)' 같은 제목 → 타입 번호 목록
- 쪽 왼쪽 아래 RS-232c 설정 표 → 'Data bit 8, Parity None, Stop bit 1, Baudrate 9600bps'
  (PDF 글자 추출 시 항목 이름과 값이 따로 떨어져 나오므로 글자 위치로 짝을 맞춤)
- 'Type Setting Method' 쪽 → 저울에서 타입을 바꾸는 방법 쪽으로 표시
- 질문에서 '6번 프로토콜', '타입6', 'typ 6', 'type#6' → 6
"""
import re

SERIAL_LABELS = {"databit": "Data bit", "parity": "Parity", "stopbit": "Stop bit", "baudrate": "Baudrate"}
TITLE_RE = re.compile(r"ECR\s*Type\s*#[^\n]*", re.I)


def guess_doc_type(*names: str) -> str:
    """파일명·문서 ID·이름에 ECR/Protocol 이 있으면 프로토콜 방식 유형, 아니면 첫 번째 보이는 유형"""
    import lists
    if re.search(r"ecr|protocol|프로토콜", " ".join(names), re.I):
        return lists.protocol_type_id()
    return next((t["id"] for t in lists.load()["doc_types"] if not t.get("hidden")), "user")


def page_types(text: str):
    """쪽 글에서 'ECR Type#0, #1' 제목과 타입 번호 [0, 1]"""
    m = TITLE_RE.search(text)
    if not m:
        return "", []
    title = " ".join(m.group(0).split())
    return title, [int(x) for x in re.findall(r"#\s*(\d{1,2})", title.split("(")[0])]


def serial_config(textpage) -> str:
    """RS-232c 설정 표를 글자 위치(같은 줄, 오른쪽 칸)로 읽음. 표가 없으면 빈 문자열"""
    chars = []
    for i in range(textpage.count_chars()):
        ch = textpage.get_text_range(i, 1)
        if ch.strip():
            l, b, r, t = textpage.get_charbox(i)
            chars.append((l, r, (b + t) / 2, ch))
    text = "".join(c[3] for c in chars)
    found = {}
    for key, name in SERIAL_LABELS.items():
        m = re.search(r"\s*".join(re.escape(c) for c in key), text, re.I)
        if not m:
            continue
        lab = chars[m.start():m.end()]
        end_x, cy = max(c[1] for c in lab), sum(c[2] for c in lab) / len(lab)
        row = sorted((c for c in chars if abs(c[2] - cy) < 4 and end_x + 2 < c[0] < end_x + 150), key=lambda c: c[0])
        val, last = "", None
        for c in row:
            if last is not None and c[0] - last > 12:     # 칸이 끝나면 멈춤
                break
            val += c[3]
            last = c[1]
        if val:
            found[name] = val
    return ", ".join(f"{k} {v}" for k, v in found.items())


def wiring_note(page, textpage) -> str:
    """케이블 배선도(양쪽 D-Sub 핀을 잇는 선)를 읽어 다이렉트/크로스 판정.
    PDF 글자만으로는 선이 어떻게 이어졌는지 알 수 없어서, 선 끝점 옆의 핀 번호를 찾아 짝을 맞춤"""
    import ctypes
    import pypdfium2.raw as raw
    digits = []
    for i in range(textpage.count_chars()):
        ch = textpage.get_text_range(i, 1)
        if ch.isdigit():
            l, b, r, t = textpage.get_charbox(i)
            digits.append(((l + r) / 2, (b + t) / 2, ch))

    def pin_near(x, y, side):
        cand = [(abs(dx), d) for dx_x, dy, d in digits
                for dx in [dx_x - x] if abs(dy - y) < 6 and 2 < (dx if side > 0 else -dx) < 30]
        return min(cand)[1] if cand else None

    pairs = []
    for o in page.get_objects(max_depth=6):
        if o.type != raw.FPDF_PAGEOBJ_PATH or raw.FPDFPath_CountSegments(o.raw) != 2:
            continue
        pts = []
        for i in range(2):
            seg = raw.FPDFPath_GetPathSegment(o.raw, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y))
            pts.append((x.value, y.value))
        (x1, y1), (x2, y2) = sorted(pts)
        if x2 - x1 < 150:
            continue
        a, b = pin_near(x1, y1, -1), pin_near(x2, y2, +1)
        if a and b:
            pairs.append((int(a), int(b)))
    if len(pairs) < 2:
        return ""
    pairs.sort()
    cross = any(a != b for a, b in pairs)
    kind = "크로스 케이블(Null modem: 송신·수신 선이 교차)" if cross else "다이렉트 케이블(같은 번호 핀끼리 연결)"
    return "[케이블 배선] " + ", ".join(f"저울 {a}번 핀 ↔ ECR/PC {b}번 핀" for a, b in pairs) + f" → {kind}"


def enrich_pages(pages: list, pdf_path) -> list:
    """프로토콜 문서의 쪽 글 앞에 [ECR 타입]·[시리얼 설정]·[설정 방법] 머리말을 붙이고 표시 정보 추가"""
    import pypdfium2 as pdfium
    from pdf_lock import PDF_LOCK

    with PDF_LOCK:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            serials = [serial_config(pdf[i].get_textpage()) for i in range(len(pdf))]
            wirings = [wiring_note(pdf[i], pdf[i].get_textpage()) for i in range(len(pdf))]
        finally:
            pdf.close()
    for p, serial, wiring in zip(pages, serials, wirings):
        title, nums = page_types(p["text"])
        head = []
        if title:
            p["title"] = title
            p["ecr_types"] = nums
            head.append(f"[ECR 타입] {title} (타입 번호 {', '.join(map(str, nums))})")
        if serial:
            head.append(f"[시리얼 설정(RS-232c)] {serial}")
        if wiring:
            head.append(wiring)
        if re.search(r"Setting\s*Method", p["text"], re.I):
            p["setting"] = True
            p["title"] = p.get("title") if title else "Type Setting Method (저울에서 ECR 타입 설정 방법)"
            head.append("[저울 설정 방법] 저울에서 ECR 타입(USB: typ xx / RS232: r Ecr)을 바꾸는 키 조작 순서")
        if len((p.get("title") or "").strip()) <= 2:      # 나침반 글자(N/S/E/W)가 제목으로 잡힌 경우
            lines = [l.strip() for l in p["text"].split("\n") if len(l.strip()) >= 6 and not l.strip().startswith("페이지")]
            p["title"] = lines[0][:60] if lines else p.get("title", "")
        if head:
            p["text"] = "\n".join(head) + "\n" + p["text"]
    return pages


_Q_TYPE = re.compile(r"(?:ecr\s*)?(?:type|타입|typ|프로토콜)\s*(?:#|no\.?|번호)?\s*(\d{1,2})(?!\d)", re.I)
_Q_BEON = re.compile(r"(?<!\d)(\d{1,2})\s*번", re.I)
_Q_NUM = re.compile(r"(?<![\d.#])(\d{1,2})(?![\d.]|\s*(?:kg|g\b|lb|bps|byte|초|분|시|개))", re.I)
_Q_PROTO_WORD = re.compile(r"ecr|type|타입|typ|프로토콜|protocol|통신|pos|포스", re.I)


def question_types(question: str) -> set:
    """질문 속 ECR 타입 번호. '6번'처럼 '번'만 있으면 프로토콜 관련 단어가 함께 있을 때만 인정"""
    q = question or ""
    nums = {int(n) for n in _Q_TYPE.findall(q)}
    if _Q_PROTO_WORD.search(q):
        nums |= {int(n) for n in _Q_BEON.findall(q)}
    if nums:   # 'Type 36이랑 37' → 함께 적힌 다른 번호도
        nums |= {int(n) for n in _Q_NUM.findall(q)}
    return nums
