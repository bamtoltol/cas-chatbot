"""
[5단계] 성능 평가 - 테스트 질문셋(data/test_questions.csv)으로 챗봇 성능을 자동 측정

실행
  python step5_evaluate.py            → 전체 평가 (Gemini 사용: 질문 재작성 + 검색 + 답변 생성)
  python step5_evaluate.py --search   → 검색만 비교 평가 (답변 생성 없이 검색 방식 4가지 비교, 빠름)

결과 (eval 폴더)
  eval_result.csv          질문별 결과 (엑셀로 열기)
  eval_summary.txt         요약 점수
  confusion_escalate.png   2×2 혼동행렬 (직접 답변 / 기술문의 이관)
  confusion_category.png   5×5 혼동행렬 (문의 유형)
  search_comparison.png    검색 방식별 Top-1 / Top-5 정확도 (--search)
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent
OUT = BASE / "eval"
CATS = ["상품", "라벨·프린터", "바코드", "저울설정·에러", "이관"]

# 매뉴얼 쪽(PDF 페이지) → 문의 유형 (CL5000/5200/5500 국문 매뉴얼 목차 기준)
PAGE_CAT = [((54, 57), "바코드"), ((75, 75), "바코드"),
            ((38, 53), "상품"), ((58, 65), "상품"),
            ((28, 33), "라벨·프린터"), ((74, 74), "라벨·프린터"), ((76, 89), "라벨·프린터"),
            ((66, 73), "저울설정·에러"), ((90, 112), "저울설정·에러"), ((148, 163), "저울설정·에러")]


def page_category(page):
    for (a, b), c in PAGE_CAT:
        if a <= page <= b:
            return c
    return "기타"


def load_tests():
    with open(BASE / "data" / "test_questions.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["expected"] = [int(p) for p in r["expected_pages"].split(";") if p.strip()]
    return rows


def setup_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def draw_confusion(plt, matrix, labels, title, path, xlabel="AI 판단", ylabel="정답"):
    fig, ax = plt.subplots(figsize=(1.4 * len(labels) + 2, 1.2 * len(labels) + 1.6))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=12)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = int(matrix[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                    color="white" if v > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def hit(retrieved, expected, k):
    return any(p in expected for p in retrieved[:k])


# ─────────────────────────────────────────────
# 검색만 비교 (답변 생성 없음)
# ─────────────────────────────────────────────
def eval_search(tests):
    import rag

    configs = [
        ("① 키워드만", dict(use_embedding=False, use_toc=False, use_glossary=False), False),
        ("② +목차·용어사전", dict(use_embedding=False, use_toc=True, use_glossary=True), False),
        ("③ +임베딩", dict(use_embedding=True, use_toc=True, use_glossary=True), False),
        ("④ +질문 재작성(전체)", dict(use_embedding=True, use_toc=True, use_glossary=True), True),
    ]
    targets = [t for t in tests if t["expected"]]
    has_emb = (BASE / "data" / "index" / "CL5200N_KOR.npy").exists()
    rows, summary = [], []
    for name, opts, rewrite in configs:
        if opts["use_embedding"] and not has_emb:
            print(f"  (건너뜀) {name}: 임베딩 인덱스가 없습니다")
            continue
        top1 = top5 = 0
        for t in targets:
            m = rag.select_manual(t["product"], t["country"], t["model"])
            q = t["question"]
            if rewrite:
                q = (q + " " + rag.rewrite_query(q, m["manual_id"])).strip()
            got = [h["page"] for h in rag.search(m["manual_id"], q, **opts)]
            h1, h5 = hit(got, t["expected"], 1), hit(got, t["expected"], 5)
            top1 += h1
            top5 += h5
            rows.append({"config": name, "no": t["no"], "question": t["question"],
                         "expected": t["expected_pages"], "retrieved": ";".join(map(str, got)),
                         "top1": int(h1), "top5": int(h5)})
        n = len(targets)
        summary.append((name, top1 / n, top5 / n))
        print(f"  {name:<20} Top-1 {top1}/{n} ({top1 / n:.0%})   Top-5 {top5}/{n} ({top5 / n:.0%})")

    with open(OUT / "search_result.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt = setup_font()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(summary))
    ax.bar(x - 0.18, [s[1] * 100 for s in summary], 0.36, label="Top-1", color="#2b6cb0")
    ax.bar(x + 0.18, [s[2] * 100 for s in summary], 0.36, label="Top-5", color="#90cdf4")
    for i, s in enumerate(summary):
        ax.text(i - 0.18, s[1] * 100 + 1.5, f"{s[1]:.0%}", ha="center", fontsize=10)
        ax.text(i + 0.18, s[2] * 100 + 1.5, f"{s[2]:.0%}", ha="center", fontsize=10)
    ax.set_xticks(x, [s[0] for s in summary])
    ax.set_ylim(0, 110)
    ax.set_ylabel("정답 쪽을 찾은 비율 (%)")
    ax.set_title(f"검색 방식별 정확도 (매뉴얼에 답이 있는 질문 {len(targets)}개)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "search_comparison.png", dpi=160)
    plt.close(fig)
    return summary


# ─────────────────────────────────────────────
# 전체 평가 (Gemini 답변 생성 포함)
# ─────────────────────────────────────────────
def eval_full(tests):
    import rag

    rows = []
    for t in tests:
        print(f"  [{t['no']:>2}] {t['question']} ...", end=" ", flush=True)
        t0 = time.time()
        try:
            r = rag.answer(t["question"], product=t["product"], model=t["model"], country=t["country"])
            err = ""
        except Exception as e:
            r, err = {"answer": "", "escalate": True, "retrieved_pages": [], "figures": [],
                      "elapsed_ms": int((time.time() - t0) * 1000), "model_used": "실패"}, str(e)[:120]
        got = r.get("retrieved_pages", [])
        pred_cat = "이관" if r["escalate"] else page_category((r.get("sources") or [{"page": got[0] if got else 0}])[0]["page"])
        menu_ok = "" if not t["expected_menu"] else int(t["expected_menu"] in r["answer"])
        row = {
            "no": t["no"], "question": t["question"], "model": t["model"], "country": t["country"],
            "expected_pages": t["expected_pages"], "retrieved_pages": ";".join(map(str, got)),
            "top1": "" if not t["expected"] else int(hit(got, t["expected"], 1)),
            "top5": "" if not t["expected"] else int(hit(got, t["expected"], 5)),
            "expected_menu": t["expected_menu"], "menu_in_answer": menu_ok,
            "should_escalate": t["should_escalate"], "escalated": "Y" if r["escalate"] else "N",
            "escalate_ok": int((t["should_escalate"] == "Y") == bool(r["escalate"])),
            "category": t["category"], "pred_category": pred_cat,
            "figures": len(r.get("figures", [])), "elapsed_s": round(r["elapsed_ms"] / 1000, 1),
            "model_used": r.get("model_used", "-"), "error": err,
            "answer": r["answer"].replace("\n", " / ")[:300],
        }
        rows.append(row)
        print(f"{'이관' if r['escalate'] else '답변'} · {row['elapsed_s']}초")

    with open(OUT / "eval_result.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def rate(key):
        vals = [r[key] for r in rows if r[key] != ""]
        return sum(vals), len(vals)

    t1, n1 = rate("top1")
    t5, n5 = rate("top5")
    mo, mn = rate("menu_in_answer")
    eo, en = rate("escalate_ok")
    times = [r["elapsed_s"] for r in rows if not r["error"]]
    fails = sum(1 for r in rows if r["error"])
    fallback = sum(1 for r in rows if r["model_used"] not in ("-", "실패", None) and r["model_used"] != rows[0]["model_used"])
    direct = [r for r in rows if r["should_escalate"] == "N" and r["escalated"] == "N"]
    fig_rate = sum(1 for r in direct if r["figures"] > 0) / max(1, len(direct))
    cat_ok = sum(1 for r in rows if r["category"] == r["pred_category"])

    lines = [
        f"평가 질문 수: {len(rows)}개",
        f"검색 Top-1 정확도: {t1}/{n1} ({t1 / max(1, n1):.0%})",
        f"검색 Top-5 정확도: {t5}/{n5} ({t5 / max(1, n5):.0%})",
        f"메뉴코드 포함률: {mo}/{mn} ({mo / max(1, mn):.0%})",
        f"기술문의 이관 판단 정확도: {eo}/{en} ({eo / max(1, en):.0%})",
        f"문의 유형 분류 정확도: {cat_ok}/{len(rows)} ({cat_ok / len(rows):.0%})",
        f"직접 답변 중 그림 첨부율: {fig_rate:.0%}",
        f"평균 응답 시간: {np.mean(times):.1f}초 / 중앙값 {np.median(times):.1f}초 / 최대 {max(times):.1f}초" if times else "응답 시간: 측정 불가",
        f"API 실패: {fails}건, 대체 모델 사용: {fallback}건",
    ]
    (OUT / "eval_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))

    plt = setup_font()
    esc = np.zeros((2, 2), dtype=int)
    for r in rows:
        esc[int(r["should_escalate"] == "Y"), int(r["escalated"] == "Y")] += 1
    draw_confusion(plt, esc, ["직접 답변", "기술문의 이관"], "기술문의 이관 판단 (2×2)", OUT / "confusion_escalate.png")

    cm = np.zeros((len(CATS), len(CATS)), dtype=int)
    for r in rows:
        if r["pred_category"] in CATS:
            cm[CATS.index(r["category"]), CATS.index(r["pred_category"])] += 1
    draw_confusion(plt, cm, CATS, "문의 유형 분류 (5×5)", OUT / "confusion_category.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tests = load_tests()
    print(f"테스트 질문 {len(tests)}개 로드")
    if "--search" in sys.argv:
        eval_search(tests)
    else:
        eval_full(tests)
    print(f"\n결과 저장 위치: {OUT}")
