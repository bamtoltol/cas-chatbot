"""
저울 화면 사진의 글자(OCR) 보정 — 7세그먼트 표시 대응

CL5500N-D, CL3000 처럼 7세그먼트 화면은 글자가 매뉴얼과 다르게 보인다.
  화면 'Adn not in CodE01'  ↔  매뉴얼 'ADM NOT IN CODE 01'
그래서 OCR 글자와 매뉴얼 속 화면 문구를 '7세그먼트에서 헷갈리는 글자는 같은 글자로' 바꿔 비교하고,
맞으면 매뉴얼 표기 그대로 돌려준다 (검색·AI 에 매뉴얼 말로 전달).

화면 윗줄의 모델명(CL5500N-D)·펌웨어 버전(V3.04.7)도 읽어 둔다.
"""
import re

# 7세그먼트에서 모양이 같거나 OCR 이 자주 바꿔 읽는 글자 → 같은 대표 글자
_SEG = str.maketrans({
    "m": "n", "M": "n", "N": "n", "n": "n",
    "o": "0", "O": "0", "0": "0", "Q": "0", "q": "0",
    "d": "d", "D": "d",
    "e": "e", "E": "e",
    "s": "5", "S": "5", "5": "5",
    "i": "1", "I": "1", "l": "1", "L": "c", "1": "1", "|": "1", "!": "1",   # 7세그먼트 C 를 OCR 이 L 로 읽음
    "b": "8", "B": "8", "8": "8",
    "g": "6", "G": "6", "6": "6",
    "z": "2", "Z": "2", "2": "2",
    "u": "u", "U": "u", "v": "u", "V": "u",
    "a": "a", "A": "a", "c": "c", "C": "c", "[": "c", "(": "c", "h": "h", "H": "h", "r": "r", "R": "r",
    "t": "t", "T": "t", "y": "y", "Y": "y", "p": "p", "P": "p", "f": "f", "F": "f",
})


def canon(s: str) -> str:
    """비교용 글자: 헷갈리는 글자를 하나로, 공백·기호 제거"""
    return re.sub(r"[^0-9a-z]", "", (s or "").translate(_SEG).lower())


# 매뉴얼 속 화면 문구 후보: 대문자 단어 2개 이상 (ADM NOT IN CODE 01, PEEL-OFF, NO INDICATION …)
#                         또는 Error/Err 가 들어간 짧은 구 (Zero Range Error, Network Connection Error)
_UPPER = re.compile(r"\b[A-Z][A-Z0-9\-\.]*(?:[ \t]+[A-Z0-9][A-Z0-9\-\.]*){1,6}\b")
_ERRP = re.compile(r"\b(?:[A-Za-z][A-Za-z0-9\-]*[ \t]+){0,3}(?:Error|ERROR|Err|ERR)\b(?:[ \t]+\d{1,3})?")
_SINGLE = re.compile(r"\b[A-Z]{2,}[\-][A-Z]{2,}\b")          # PEEL-OFF 같은 한 단어
_TITLE = re.compile(r"\b[A-Z][a-z]{2,}[ \t]+[A-Z][a-z]{2,}\b")                     # Paper End, Zero Range
_MIXED = re.compile(r"\b(?:[A-Z][a-z]{1,10}[ \t]+[A-Z]{3,}|[A-Z]{3,}[ \t]+[A-Z][a-z]{1,10})\b")   # Open TPH, TPH Open

_cache = {}


def phrases_from_pages(pages: list) -> list:
    out = set()
    for p in pages:
        t = p.get("text") or ""
        # 대문자 구는 에러·메시지 쪽에서만 뽑음 (키 이름 'SAVE PLU' 같은 것이 화면 문구로 잡히지 않게)
        err_page = len(re.findall(r"에러|오류|메시지|메세지|error|err\b", t, re.I)) >= 2
        for rx in ((_UPPER, _ERRP, _SINGLE, _MIXED, _TITLE) if err_page else (_ERRP, _SINGLE)):
            for m in rx.finditer(t):
                ph = re.sub(r"\s+", " ", m.group(0)).strip(" .-")
                ws = ph.split(" ")
                if len(ws) > 2 and ws[0] in ws[1:]:          # 표 칸이 이어 붙음 'ADM NOT IN CODE ADM NOT IN' → 'ADM NOT IN CODE'
                    ph = " ".join(ws[:ws.index(ws[0], 1)])
                c = canon(ph)
                if (5 <= len(c) <= 40 and not re.fullmatch(r"[0-9]+", c)
                        and not MODEL_RE.fullmatch(ph.strip())):          # 'CL 5200' 같은 모델명은 화면 문구 아님
                    out.add(ph)
    return sorted(out, key=len, reverse=True)


def known_phrases(manual_ids: list, load_pages) -> list:
    """문서별로 한 번만 뽑아 둠"""
    out = []
    for mid in manual_ids:
        if mid not in _cache:
            try:
                _cache[mid] = phrases_from_pages(load_pages(mid))
            except Exception as e:
                print(f"⚠ 화면 문구 목록 실패 {mid}: {e}")
                _cache[mid] = []
        out += _cache[mid]
    return out


# 매뉴얼에서 못 찾아도 꼭 맞춰야 하는 대표 문구 (세그먼트 표시로 자주 나오는 것)
FALLBACK = re.compile(r"a\s*d\s*[mn]\W*n\s*[o0]\s*t\W*[i1l]\s*n\W*c\s*[o0]\s*d\s*e\W*([0-9oO]{1,2})", re.I)


# 화면 테두리·키에 인쇄된 표시 글자 (에러 문구가 아님): 사진마다 찍혀서 문구로 잘못 잡히던 것
BEZEL = {canon(w) for w in (
    "AUTO", "SAVE", "PREPACK", "PRE-PACK", "PRE PACK", "SHIFT", "D/C", "TR", "NET", "ST", "ZERO", "TARE",
    "PRESET TARE", "UNIT PRICE", "TOTAL PRICE", "WEIGHT", "LN", "LANG", "USB CONNECT", "AUTO SAVE",
    "SAVE PLU", "PRINT", "FEED", "PLU", "DATE TIME", "OVER RIDE", "MISC WEIGHED", "MISC BY COUNT")}

# 7세그먼트 'CODE 01' 을 OCR 이 'LodEOi', '[odE0l' 처럼 읽는 경우 (C↔L·[, 0↔O, 1↔i·l·|)
_CODE_LOOSE = re.compile(r"[cl\[\(]\s*[o0]\s*d\s*e\s*([0-9oOiIl|]{1,2})(?![0-9])", re.I)


def fix_display_text(ocr_text: str, phrases: list) -> list:
    """OCR 글자에서 매뉴얼 화면 문구를 찾아 매뉴얼 표기로 (긴 것부터, 최대 3개)"""
    c = canon(ocr_text)
    if not c:
        return []
    found = []
    for ph in phrases:
        k = canon(ph)
        if len(k) >= 5 and k in c and k not in BEZEL and not any(k in canon(f) for f in found):
            found.append(ph)
            if len(found) >= 3:
                break
    # ADM NOT IN CODE: 두 줄 화면은 OCR 순서가 섞임 ('not in' / 'Adn CodE01') → 낱말이 다 있으면 인정
    # 두 줄 화면·짧은 단어 누락: 정확히 맞는 문구가 없을 때만, 3낱말 이상 문구의 긴 낱말(4글자 이상)이 모두 있고
    # 글자 60% 이상이 읽혔으면 인정 (순서 무관). 숫자는 앞 낱말에 붙여 비교 (CODE 01 ≠ CODE 03)
    if not found:
        for ph in phrases:
            toks = [w for w in re.split(r"[\s/]+", re.sub(r"[()]", " ", ph)) if canon(w)]
            words = []
            for w in toks:
                if re.fullmatch(r"\d{1,3}", w) and words:
                    words[-1] += canon(w)
                else:
                    words.append(canon(w))
            if len(words) < 3 or len(set(words)) < len(words):     # 표 머리글이 이어 붙은 'ADM NOT IN CODE ADM NOT IN' 등 제외
                continue
            longw = [w for w in words if len(w) >= 4 and w not in BEZEL]
            total = sum(len(w) for w in words)
            if (len(words) >= 2 and longw and all(w in c for w in longw)
                    and sum(len(w) for w in words if w in c) >= 0.6 * total
                    and canon(ph) not in BEZEL and not any(canon(ph) in canon(f) or canon(f) in canon(ph) for f in found)):
                found.append(ph)
                if len(found) >= 3:
                    break
    m = FALLBACK.search(ocr_text or "")
    code = m.group(1) if m else None
    if not code and "n0t1n" in c:                    # 'ADM' 이 잘려도(사진 가장자리) 'NOT IN CODE 0x' 면 인정
        k = re.search(r"c0de([0-9]{1,2})", c)
        code = k.group(1) if k else None
    if not code and "n0t" in c:                      # 두 줄 7세그먼트: 'Adn'·'in' 을 못 읽고 'not' + 'LodEOi' 만 남은 경우
        k = _CODE_LOOSE.search(ocr_text or "")
        if k:
            code = re.sub(r"[iIl|]", "1", k.group(1)).upper().replace("O", "0")
    numbered = f"ADM NOT IN CODE {code.upper().replace('O', '0').zfill(2)}" if code else ""
    if code and not any(canon(numbered) == canon(f) for f in found):
        found = [f for f in found if canon(f) not in canon(numbered)]     # 번호 없는 'ADM NOT IN CODE'·'ADM' 조각 정리
        found.insert(0, numbered)
    pos = lambda f: c.find(canon(f)) if canon(f) in c else -1
    found.sort(key=lambda f: (pos(f) < 0, pos(f)))      # 화면에 나온 순서대로 (PAPER END → Press FEED)
    return found[:3]


MODEL_RE = re.compile(r"\b((?:CL|CN|LP|PDN|ER|PR)\s?-?\s?\d{3,4}[A-Z]{0,2}(?:-[A-Z0-9]{1,3})?)\b", re.I)
FW_RE = re.compile(r"(?<![A-Za-z])[VvUu]\s?(\d{1,2}\s?[.,]\s?\d{1,2}(?:\s?[.,]\s?\d{1,3})?)")   # V3.04.7 / V3, 02, 7


def read_model_fw(ocr_text: str) -> tuple:
    """화면에 뜬 모델명·펌웨어 버전 (예: 'CL5500N-D LB V3.04.7(A)' → ('CL5500N-D', '3.04.7'))"""
    t = ocr_text or ""
    t2 = t
    for _ in range(3):                                   # 7세그먼트 0 이 O 로 읽힌 경우 (CL55OON → CL5500N)
        t2 = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", t2)
    m = MODEL_RE.search(t2)
    f = FW_RE.search(t)
    model = re.sub(r"\s", "", m.group(1)).upper() if m else ""
    return model, (re.sub(r"\s?[.,]\s?", ".", f.group(1)) if f else "")
