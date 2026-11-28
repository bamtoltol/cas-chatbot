"""
[분류 모델 학습·평가] data/intent_train.csv 로 문의 분류 모델을 학습하고 성능을 측정

실행: python step6_train_classifier.py
  1) 5겹 교차검증(5-fold cross validation)으로 정확도와 혼동행렬 출력
     - 데이터를 5조각으로 나눠, 4조각으로 학습하고 나머지 1조각으로 시험하는 것을 5번 반복
     - 학습에 쓰지 않은 문장으로 시험하므로 '처음 보는 질문'에 대한 성능을 추정할 수 있음
  2) 전체 데이터로 다시 학습해 data/intent_model.json 저장 (서버가 이 파일을 사용)
  3) eval/confusion_intent.png 저장 (혼동행렬 그림)

학습 데이터를 늘리려면 intent_train.csv 에 '문장,유형,긴급도' 한 줄씩 추가 후 다시 실행
"""
import random
from pathlib import Path

from intent_model import NaiveBayes, load_data, train_and_save, urgency_rule

BASE = Path(__file__).parent
K = 5


def cross_validate(texts, labels, seed=42):
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::K] for i in range(K)]
    preds = [None] * len(texts)
    for k in range(K):
        test = set(folds[k])
        tr = [i for i in idx if i not in test]
        m = NaiveBayes().fit([texts[i] for i in tr], [labels[i] for i in tr])
        for i in test:
            preds[i] = m.predict(texts[i])[0]
    return preds


def report(name, labels, preds, classes):
    acc = sum(a == b for a, b in zip(labels, preds)) / len(labels)
    print(f"\n[{name}] 정확도 {acc:.1%} ({sum(a == b for a, b in zip(labels, preds))}/{len(labels)})")
    w = max(len(c) for c in classes) + 2
    print(" " * w + "".join(f"{c:>{w}}" for c in classes) + "   ← 예측")
    matrix = []
    for c in classes:
        row = [sum(1 for a, b in zip(labels, preds) if a == c and b == p) for p in classes]
        matrix.append(row)
        print(f"{c:<{w}}" + "".join(f"{v:>{w}}" for v in row))
    wrong = [(t, a, b) for t, a, b in zip(TEXTS, labels, preds) if a != b]
    if wrong:
        print("  틀린 예:", "; ".join(f"'{t}' 정답 {a} → 예측 {b}" for t, a, b in wrong[:6]))
    return acc, matrix


def draw(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception:
        print("(matplotlib 없음 → 그림 생략)")
        return
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6))
    for ax, (title, classes, matrix, acc) in zip(axes, results):
        import numpy as np
        mtx = np.array(matrix)
        ax.imshow(mtx, cmap="Blues", vmin=0, vmax=max(1, mtx.max()))
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("모델 예측")
        ax.set_ylabel("정답")
        ax.set_title(f"{title} (정확도 {acc:.0%})")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, int(mtx[i, j]), ha="center", va="center",
                        color="white" if mtx[i, j] > mtx.max() / 2 else "black", fontsize=12)
    fig.suptitle("문의 분류 모델 5겹 교차검증 혼동행렬")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"그림 저장: {path}")


if __name__ == "__main__":
    TEXTS, cats, urgs = load_data()
    print(f"학습 데이터 {len(TEXTS)}문장")
    cat_classes = ["사용법", "에러·고장", "A/S·부품", "기타"]
    urg_classes = ["높음", "보통", "낮음"]
    ca, cm = report("문의 유형", cats, cross_validate(TEXTS, cats), cat_classes)
    cat_pred = cross_validate(TEXTS, cats)
    ua_nb, _ = report("긴급도 - 모델만 (비교용)", urgs, cross_validate(TEXTS, urgs), urg_classes)
    ua, um = report("긴급도 - 유형 예측 + 긴급 표현 규칙 (사용)", urgs,
                    [urgency_rule(t, c) for t, c in zip(TEXTS, cat_pred)], urg_classes)
    draw([("문의 유형", cat_classes, cm, ca), ("긴급도", urg_classes, um, ua)], BASE / "eval" / "confusion_intent.png")
    train_and_save()
    print("\n전체 데이터로 학습한 모델 저장: data/intent_model.json")
