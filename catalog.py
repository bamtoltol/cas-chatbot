"""
'뭐 있어?' 목록 — "메뉴 뭐 있어?", "파라미터 목록", "기능키 뭐뭐있어?", "뭐 물어볼 수 있어?"
AI(Gemini)를 쓰지 않고, 고른 모델·국가·권한에 맞는 항목만 모아 화면용 목록(트리)을 만든다.

화면(Lovable)에 보내는 형식  result["catalog"]
{"kind": "menu|param|key|all", "title": "...", "columns": {"menu": ["메뉴","이름"], ...},
 "items": [{"id","parent","kind","code","name","name2","group","badge","leaf","count","question"}]}
 - parent 가 "" 인 항목이 첫 화면. 항목을 누르면: leaf=false → 그 id 를 parent 로 가진 항목들로 들어감,
   leaf=true → question 문장을 채팅으로 보냄
 - group 이 있으면 화면 위 분류 버튼, 검색칸은 모든 항목(code·name·name2)에서 찾음
"""
import re

import notion_kb

LIST_RE = re.compile(
    r"(뭐\s*뭐|뭐\s*(가|들)?\s*있|무엇이?\s*있|무슨\s*\S+\s*있|어떤\s*(것|게|거|종류|항목)\S*\s*있|어떤\s*\S+\s*있"
    r"|목록|리스트|종류|전체\s*보|모두\s*보|다\s*보여|"
    r"\blist\b|\bwhat\b.*\b(are there|available|exist)|\bshow\b.*\ball\b)", re.I)
KIND_RE = [
    ("key", re.compile(r"기능\s*키|펑션\s*키|function\s*key|\bkeys?\b", re.I)),
    ("param", re.compile(r"파라미터|파라메터|parameter|\bparams?\b", re.I)),
    ("menu", re.compile(r"메뉴|menu", re.I)),
    ("all", re.compile(r"(질문|문의|물어\S*)\s*(할\s*수|볼\s*수|수\s*있|가능|있)|할\s*수\s*있는\s*(것|거|게)|what can i ask", re.I)),
]
BROAD_RE = re.compile(      # '바코드 관련 설정 다 알려줘' → 바코드가 들어간 메뉴·파라미터·기능키 목록을 골라 보게
    r"(관련|관한|대한)\s*(설정|기능|항목|것|거)?\S*\s*(다|전부|모두|전체|싹)\b|(다|전부|모두|전체)\s*(알려|보여|정리)"
    r"|\ball\b.*\b(settings?|options?)\b|\b(settings?|options?)\b.*\b(related|about)\b", re.I)
STOP = {"뭐", "뭐뭐", "뭐가", "있어", "있나요", "있어요", "있니", "있는지", "목록", "리스트", "종류", "전체", "보여줘",
        "보여주세요", "알려줘", "알려주세요", "무엇이", "어떤", "것", "게", "거", "들", "list", "show", "all", "what",
        "are", "there", "available", "the", "me", "please", "tell", "give", "알려", "보여", "가르쳐줘", "of", "settings", "setting", "options", "option", "related", "about", "나요", "있나", "있나요", "있을까", "인가요", "is", "any", "which", "관련", "관련된", "있는", "설정", "저울"}

BARE_FILL_RE = re.compile(r"(알려|보여|가르쳐|말해)\S*|뭐야|뭔가요|뭐예요|뭔데|좀|전부|다|모두|싹|please|show|tell|give|me|the|all|list"
                          r"|[?？!.,~ ]", re.I)
GROUP_KO = {"1": "상품", "2": "상품자료 I", "3": "상품자료 II", "4": "상점자료", "5": "글로벌설정",
            "6": "정산", "7": "프린터 설정", "8": "저울설정", "9": "통신"}
GROUP_EN = {"1": "PLU", "2": "Data Table 1", "3": "Data Table 2", "4": "Store Data", "5": "Global Setting",
            "6": "Report", "7": "Printer Setting", "8": "Scale Setting",
            "9": "Communication"}
TAG_KO = {"BARCODE": "바코드", "DISPLAY": "표시", "MESSAGE": "표시", "REPORT": "정산", "DATE": "날짜·시간",
          "TIME": "날짜·시간", "DATE/TIME": "날짜·시간", "SALE": "판매", "PRICE": "가격", "UNITPRICE": "가격",
          "FIXEDPRICE": "가격", "LABEL": "라벨", "WEIGHT": "중량", "FIXED": "중량", "QTY": "수량", "TAX": "세금",
          "DISCOUNT": "할인", "PLU": "상품", "TICKET": "티켓", "KEYPAD": "키패드", "SERIAL": "통신",
          "PROTOCOL": "통신", "RTT": "통신", "TOTAL": "합산", "ADD/TOTAL": "합산", "SCANNER": "스캐너"}
COLUMNS = {"ko": {"menu": ["메뉴", "이름"], "param": ["번호", "한글 이름", "영문 이름"],
                  "key": ["번호", "저울 키 이름", "한글 이름"], "all": ["", "이름"]},
           "en": {"menu": ["Menu", "Name"], "param": ["No.", "Name", "Korean name"],
                  "key": ["No.", "Key", "Description"], "all": ["", "Name"]}}
KIND_NAME = {"ko": {"menu": "메뉴", "param": "파라미터", "key": "기능키"},
             "en": {"menu": "menus", "param": "parameters", "key": "function keys"}}


def detect(question: str):
    """목록 질문이면 (kind, 범위 단어들), 아니면 None"""
    q = question or ""
    if notion_kb.codes_in(q):            # 'P535 목록' 처럼 번호를 콕 집으면 목록이 아니라 그 항목 질문
        return None
    kind = next((k for k, r in KIND_RE if r.search(q)), None)
    if kind == "all":
        return "all", []
    if not kind and (BROAD_RE.search(q) or (LIST_RE.search(q) and re.search(r"관련|설정|기능|항목|related|settings?", q, re.I))):
        kind = "all"                     # 주제만 말하고 '다 알려줘' → 메뉴·파라미터·기능키를 모두 모아서 (아래에서 주제어로 거름)
        broad = True
    else:
        broad = False
        if not kind:
            return None
        if not LIST_RE.search(q):
            # '기능키 알려줘', '파라미터 보여줘' 처럼 종류 이름 + '알려줘'만 있으면 목록 질문
            # ('기능키 설정 알려줘'처럼 다른 말이 남으면 그 항목 질문으로 둠)
            rest = q
            for _, r in KIND_RE:
                rest = r.sub(" ", rest)
            if re.search(r"[가-힣A-Za-z0-9]{2,}", BARE_FILL_RE.sub(" ", rest)):
                return None
    rest = q
    for _, r in KIND_RE:
        rest = r.sub(" ", rest)
    rest2 = LIST_RE.sub(" ", rest)
    if not re.search(r"[가-힣A-Za-z0-9]{2,}", rest2) and not re.search(r"[가-힣]", rest):
        rest2 = rest                     # 영어 'what … are there'는 문장 전체가 지워짐 → 원문에서 불용어만 빼기
        # (한국어 '기능키 뭐있어'는 띄어쓰기 없이 '뭐있' 만 지워져 '어'가 남음 → 원문으로 되돌리면 '뭐있어'가 주제어가 돼 목록이 비었음)
    words = [w for w in re.findall(r"[가-힣A-Za-z0-9/]{2,}", rest2) if w.lower() not in STOP]
    words = [re.sub(r"(은|는|이|가|을|를|에|의|에서|으로|로|만|도)$", "", w) for w in words]
    words = [w for w in words if len(w) >= 2]
    if broad:
        words = [w for w in words if not re.fullmatch(r"(다|전부|모두|전체|알려\S*|보여\S*|정리\S*|관한|대한|기능|항목)", w)]
        if not words:                    # 주제어가 없으면 목록 질문이 아님 ('다 알려줘'만으로는 판단 안 함)
            return None
    return kind, words


def _lang(question: str) -> str:
    from rag import is_korean          # 번호만 쓴 질문(M1873)도 한국어
    return "ko" if is_korean(question) else "en"


def _q(code: str, name: str, lang: str, kind: str) -> str:
    if lang == "ko":
        return f"{code} {name} {'사용 방법' if kind == 'key' else '설정 방법'}"
    return f"How to use {code} {name}"


def _match(words, *texts) -> bool:
    t = " ".join(x or "" for x in texts).lower().replace("메세지", "메시지")
    return all(w.lower().replace("메세지", "메시지") in t for w in words)


# ── 메뉴: 사용자 매뉴얼 목차 + 메뉴 매뉴얼(같은 번호 안의 세부 항목) ──
def _common(names):
    """이름 없는 묶음(1880) → 하위 이름의 공통 앞부분 ('기능키 설정', '기능키 사용 설정' → '기능키')"""
    ws = [n.split() for n in names if n]
    out = []
    for parts in zip(*ws) if ws else []:
        if len(set(parts)) != 1:
            break
        out.append(parts[0])
    return " ".join(out)


COUNTRY_KO = {"south korea": "한국", "korea": "한국", "united states": "미국", "usa": "미국", "japan": "일본",
              "china": "중국", "united kingdom": "영국", "germany": "독일", "france": "프랑스", "canada": "캐나다",
              "australia": "호주", "india": "인도", "vietnam": "베트남", "thailand": "태국"}


def _menu(manuals, notion, role, lang, toc_names, ko_names):
    names = {}
    for m in manuals:
        for c, n in toc_names(m["manual_id"]).items():
            names.setdefault(c, n)
    if lang == "ko":                      # 한국어 질문 → 같은 번호의 국문 이름을 우선
        for c, n in ko_names.items():
            if not re.fullmatch(r"[\s\d.]*", n or ""):
                names[c] = n
    for c in [c for c, n in names.items() if re.fullmatch(r"[\s\d.]*", n or "") and c[2:] == "00"]:
        del names[c]                      # 목차 이름이 번호뿐(1900)이면 이름 없는 걸로 → 아래 기본 이름(통신)
    if lang != "ko":                      # 영어 질문 → 영문 목차에 없는 묶음(1600 등)은 국문 대신 영어 기본 이름
        for c in {c[:2] + "00" for c in list(names) + list(ko_names) if len(c) == 4}:
            if (c not in names or re.search(r"[가-힣]", names[c])) and c[1] in GROUP_EN:   # 국문 매뉴얼뿐인 모델도
                names[c] = GROUP_EN[c[1]]
    for c, n in ko_names.items():         # 목차를 못 읽은 문서(영문 등)는 국문 이름으로 채움
        if not re.fullmatch(r"[\s\d.]*", n or "") or c[2:] != "00":
            names.setdefault(c, n)
    subs = {}                             # 메뉴 매뉴얼에서 같은 번호에 여러 항목 (M1873 판매기능 설정 → 세부 기능)
    for k in ("normal", "define"):
        for _, e in notion[k]:
            if e["kind"] != "menu":
                continue
            c = (e.get("code") or "")[1:]
            if c:
                names.setdefault(c, e.get("title_ko") or e.get("title") or c)
                subs.setdefault(c, []).append((e, k))
    groups = GROUP_KO if lang == "ko" else GROUP_EN
    items, byid = [], {}

    def node(id_, parent, code, name, group=""):
        if id_ not in byid:
            byid[id_] = {"id": id_, "parent": parent, "kind": "menu", "code": code, "name": name, "name2": "",
                         "group": group, "badge": "", "leaf": True, "count": 0,
                         "question": _q("MENU " + code, name, lang, "menu")}
            items.append(byid[id_])
        return byid[id_]

    for code in sorted(names, key=lambda c: c.upper()):
        if len(code) != 4:
            continue
        top_id, mid_id = code[:2] + "00", code[:3] + "0"
        gname = names.get(top_id) or groups.get(code[1], code[:2] + "00")
        node(top_id, "", top_id, gname, gname)
        if code == top_id:
            continue
        parent = top_id
        if code != mid_id and (mid_id in names or sum(1 for c in names if c.startswith(code[:3])) > 1):
            node(mid_id, top_id, mid_id, names.get(mid_id) or _common([n for c, n in names.items()
                                                                        if c.startswith(code[:3])]) or mid_id, gname)
            parent = mid_id
        n = node(code, parent, code, names[code], gname)
        n["parent"] = parent
        for j, (e, k) in enumerate(subs.get(code, [])):
            if len(subs[code]) < 2:
                break                     # 세부 항목이 하나뿐이면 메뉴 자체로 충분
            name = e.get("title_ko") or e.get("title") or ""
            sub = node(f"{code}#{j}", code, code, name, gname)
            sub["question"] = _q("MENU " + code, name, lang, "menu")
            sub["badge"] = "디파인" if k == "define" else ""
    for it in items:                      # 하위 항목이 있으면 '들어가기', 개수 표시
        kids = [x for x in items if x["parent"] == it["id"]]
        if kids:
            it.update(leaf=False, count=len(kids))
    return items


def _notion_flat(kind, notion, role, lang):
    items = []
    for k in ("normal", "define"):
        for _, e in notion[k]:
            if e["kind"] != kind:
                continue
            code = (e.get("code") or "").upper()
            num = int(re.sub(r"\D", "", code) or 0)
            tag = next((TAG_KO.get(t.upper(), t) for t in e.get("tags") or [] if t), "")
            badge = "디파인" if k == "define" or (e.get("is_define") and role == "rnd") else ""
            if e.get("min_role") == "rnd" or (kind == "param" and num >= 800):
                if role != "rnd":
                    continue
                badge = (badge + " · " if badge else "") + "R&D 전용"
            if kind == "param":
                name = e.get("title_ko") or e.get("title") or ""
                name2 = e.get("title_en") or ""
                if lang == "en":
                    name, name2 = name2 or name, name
                label = code
            else:                         # 기능키: 저울에 찍히는 영문 키 이름 + 한글 설명
                name = (e.get("title") or "").strip("[] ")
                name2 = e.get("title_ko") or ""
                label = str(num)
            items.append({"id": code, "parent": "", "kind": kind, "code": label, "name": name, "name2": name2,
                          "group": tag if lang == "ko" else (e.get("tags") or [""])[0], "badge": badge,
                          "leaf": True, "count": 0, "_n": num,
                          "question": _q(("기능키 " + label + "번") if kind == "key" and lang == "ko"
                                         else ("Key " + label if kind == "key" else label),
                                         f"[{name}]" if kind == "key" else name, lang, kind)})
    items.sort(key=lambda x: x.pop("_n"))
    return items


def build(kind, words, question, product, model, country, role, manuals, notion, toc_names, ko_names):
    lang = _lang(question)
    parts = {}
    if kind in ("menu", "all"):
        parts["menu"] = _menu([m for m in manuals if m.get("doc_type", "manual") != "protocol"],
                              notion, role, lang, toc_names, ko_names)
    if kind in ("param", "all"):
        parts["param"] = _notion_flat("param", notion, role, lang)
    if kind in ("key", "all"):
        parts["key"] = _notion_flat("key", notion, role, lang)
    if words:                             # '바코드 메뉴 뭐 있어?' → 이름에 그 단어가 있는 항목만 한 화면에
        for k, its in parts.items():
            hit = [dict(x, parent="") for x in its if x["leaf"] and _match(words, x["name"], x["name2"], x["group"])]
            parts[k] = hit
    if kind == "all":
        items = []
        for k, its in parts.items():
            if not its:
                continue
            top = [x for x in its if not x["parent"]]
            items.append({"id": k, "parent": "", "kind": k, "code": "", "name": KIND_NAME[lang][k], "name2": "",
                          "group": "", "badge": "", "leaf": False, "count": len(top) if k == "menu" else len(its),
                          "question": ""})
            items += [dict(x, id=f"{k}:{x['id']}", parent=f"{k}:{x['parent']}" if x["parent"] else k) for x in its]
    else:
        items = parts.get(kind) or []
    if not items:
        return None
    ctry = COUNTRY_KO.get((country or "").strip().lower(), country) if lang == "ko" else country
    where = " · ".join(x for x in (model, ctry) if x)
    n = len([x for x in items if not x["parent"]]) if kind == "menu" and not words else \
        len([x for x in items if x["leaf"]])
    if lang == "ko":
        what = ("설정 항목(메뉴·파라미터·기능키)" if words else "질문할 수 있는 항목") if kind == "all" else KIND_NAME["ko"][kind]
        scope = f"'{' '.join(words)}' 관련 " if words else ""
        title = (f"{where}에서 볼 수 있는 {scope}{what}" + (f" {n}개예요." if kind != "all" or words else "이에요.")
                 + (" 눌러서 안으로 들어가세요." if kind in ("menu", "all") and not words else " 누르면 사용 방법을 보여드려요."))
    else:
        what = "topics you can ask about" if kind == "all" else KIND_NAME["en"][kind]
        title = f"{n if kind != 'all' else ''} {what} for {where}. Tap one to see how to use it.".strip()
    return {"kind": kind, "title": title, "columns": COLUMNS[lang], "items": items}
