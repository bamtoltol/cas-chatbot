"""
티켓 이관 AI = 허깅페이스 문장 모델(e5) + 직접 학습한 로지스틱 회귀
- 입력: 문의 문장 → e5 의미 벡터(384)
- 출력 4가지: 유형(category) / 긴급도(urgency) / 이관 필요(escalate Y·N) / 담당 팀(team)
- 학습 데이터: data/intent_train.csv  (+ 나중에 R&D 피드백)
- 학습·평가는 서버에서 /admin '이관 AI 학습' 버튼으로 실행 → PRIVATE_DIR/index 에 저장
- 비교 기준(개선 전): 글자 조각 나이브 베이즈(intent_model.py)
"""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent
TRAIN_CSV = BASE / "data" / "intent_train.csv"
TARGETS = ["category", "urgency", "escalate", "team"]
SCALE = 20.0          # 정규화 벡터(길이 1)를 키워 학습을 빠르게
L2 = 1e-3

# 오타·다른 표현 시험 문장 (학습 데이터에 없는 표현)
ROBUST_TESTS = [
    ("저울 전원이 안 들어와요", "에러·고장", "Y"),
    ("기계가 아예 안켜저요", "에러·고장", "Y"),
    ("라밸이 비뚤어지게 붙어 나와요", "에러·고장", "N"),
    ("상품 새로 넣고 싶은데 어케해요", "사용법", "N"),
    ("단가를 수정하려면 어떻게 하나요", "사용법", "N"),
    ("견적 좀 보내주실 수 있나요", "기타", "Y"),
    ("로드셀 갈아야 될 것 같아요", "A/S·부품", "Y"),
    ("무게가 자꾸 튀어요", "에러·고장", "N"),
    ("손님 줄 서있는데 계산이 안돼요 빨리요", "에러·고장", "Y"),
    ("와이파이 붙이는 법", "기타", "N"),
]


def model_path():
    d = os.getenv("PRIVATE_DIR")
    return (Path(d) / "index" / "router_model.npz") if d else (BASE / "data" / "router_model.npz")


def report_path():
    return model_path().with_name("router_report.json")


def _now_kst():
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")


L2_GRID = [0.001, 0.01, 0.03, 0.1, 0.3]   # 규제 강도 후보 (클수록 확률이 덜 극단적)


def load_rows():
    with open(TRAIN_CSV, encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("escalate")]


# ── 로지스틱 회귀 (다중 분류, numpy) ─────────────
class LogReg:
    def fit(self, X, y, iters=400, lr=0.5, l2=L2):
        self.classes = sorted(set(y))
        idx = {c: i for i, c in enumerate(self.classes)}
        Y = np.zeros((len(y), len(self.classes)), dtype=np.float32)
        Y[np.arange(len(y)), [idx[v] for v in y]] = 1
        X = X * SCALE
        self.W = np.zeros((X.shape[1], len(self.classes)), dtype=np.float32)
        self.b = np.zeros(len(self.classes), dtype=np.float32)
        for _ in range(iters):
            P = self._softmax(X @ self.W + self.b)
            G = (P - Y) / len(y)
            self.W -= lr * (X.T @ G + l2 * self.W)
            self.b -= lr * G.sum(0)
        return self

    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    def proba(self, X):
        return self._softmax((X * SCALE) @ self.W + self.b)

    def predict(self, X):
        P = self.proba(X)
        return [self.classes[i] for i in P.argmax(1)], P.max(1)


# ── 평가 (5겹 교차검증: 개선 전 vs 개선 후) ──────
def _folds(n, k=5, seed=42):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    return [order[i::k] for i in range(k)]


def _confusion(truth, pred, classes):
    m = {a: {b: 0 for b in classes} for a in classes}
    for t, p in zip(truth, pred):
        if t in m and p in m[t]:
            m[t][p] += 1
    return m


def evaluate(rows, X):
    """5겹 교차검증: 개선 전(나이브 베이즈) vs 개선 후(e5+로지스틱, 규제 강도별) → 항목마다 최적 규제 선택"""
    from intent_model import NaiveBayes, urgency_rule
    texts = [r["text"] for r in rows]
    n = len(rows)
    folds = _folds(n)
    result = {}
    for target in TARGETS:
        y = [r[target] for r in rows]
        nb_pred = [None] * n
        for test in folds:
            train = np.setdiff1d(np.arange(n), test)
            nb = NaiveBayes().fit([texts[i] for i in train], [y[i] for i in train])
            for i in test:
                nb_pred[i] = nb.predict(texts[i])[0]
        tuning = {}
        for l2 in L2_GRID:
            pred, conf, ll = [None] * n, [0.0] * n, 0.0
            for test in folds:
                train = np.setdiff1d(np.arange(n), test)
                lr = LogReg().fit(X[train], [y[i] for i in train], l2=l2)
                P = lr.proba(X[test])
                for j, i in enumerate(test):
                    k = int(P[j].argmax())
                    pred[i], conf[i] = lr.classes[k], float(P[j, k])
                    ll -= np.log(max(P[j, lr.classes.index(y[i])] if y[i] in lr.classes else 1e-6, 1e-6))
            acc = sum(a == b for a, b in zip(pred, y)) / n
            tuning[l2] = {"acc": round(float(acc), 3), "logloss": round(float(ll) / n, 3), "avg_conf": round(float(np.mean(conf)), 3), "pred": pred}
        best = min(L2_GRID, key=lambda l: (-tuning[l]["acc"], tuning[l]["logloss"]))
        classes = sorted(set(y))
        result[target] = {
            "before_nb": round(sum(a == b for a, b in zip(nb_pred, y)) / n, 3),
            "after_default": tuning[L2]["acc"],                 # 보정 전 (기본 규제)
            "after_e5_lr": tuning[best]["acc"],                 # 보정 후 (최적 규제)
            "best_l2": best,
            "avg_conf_default": tuning[L2]["avg_conf"], "avg_conf_best": tuning[best]["avg_conf"],
            "tuning": {str(l): {k: v for k, v in t.items() if k != "pred"} for l, t in tuning.items()},
            "confusion_after": _confusion(y, tuning[best]["pred"], classes),
        }
        if target == "category":
            cat_lr = tuning[best]["pred"]
    hybrid = [urgency_rule(texts[i], cat_lr[i]) for i in range(n)]
    result["urgency"]["after_hybrid"] = round(sum(a == r["urgency"] for a, r in zip(hybrid, rows)) / n, 3)
    return result


# ── 학습·저장·불러오기 ───────────────────────────
def train(progress=print):
    import text_ai
    rows = load_rows()
    progress(f"학습 문장 {len(rows)}개 → 의미 벡터 변환")
    X = text_ai.embed([r["text"] for r in rows])
    progress("교차검증 평가 중")
    report = {"n_train": len(rows), "trained_at": _now_kst(), "cv": evaluate(rows, X)}
    progress("전체 데이터로 최종 학습")
    models = {t: LogReg().fit(X, [r[t] for r in rows], l2=report["cv"][t]["best_l2"]) for t in TARGETS}
    save(models)
    _cache.clear()
    report["robust_tests"] = []
    for text, cat, esc in ROBUST_TESTS:
        p = predict(text)
        report["robust_tests"].append({"text": text, "category": p["category"], "category_ok": p["category"] == cat,
                                       "escalate": "Y" if p["escalate"] else "N", "escalate_ok": (p["escalate"] == (esc == "Y")),
                                       "p_escalate": p["p_escalate"]})
    ok = sum(t["category_ok"] and t["escalate_ok"] for t in report["robust_tests"])
    report["robust_score"] = f"{ok}/{len(ROBUST_TESTS)}"
    path = report_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def save(models):
    path = model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {}
    for t, m in models.items():
        arrays[f"{t}_W"], arrays[f"{t}_b"] = m.W, m.b
        meta[t] = m.classes
    np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)


_cache = {}


def load():
    if "models" not in _cache:
        path = model_path()
        if not path.exists():
            _cache["models"] = None
        else:
            z = np.load(path, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            models = {}
            for t, classes in meta.items():
                m = LogReg()
                m.classes, m.W, m.b = classes, z[f"{t}_W"], z[f"{t}_b"]
                models[t] = m
            _cache["models"] = models
    return _cache["models"]


def available() -> bool:
    try:
        import text_ai
        return load() is not None and text_ai.ready()
    except Exception:
        return False


def predict(text: str) -> dict:
    """문장 → 유형·긴급도·이관 확률·담당 팀 (모델이 없으면 None)"""
    import text_ai
    from intent_model import urgency_rule
    models = load()
    if models is None:
        return None
    x = text_ai.embed(text)
    out = {}
    for t, m in models.items():
        P = m.proba(x)[0]
        out[t] = (m.classes[int(P.argmax())], float(P.max()), dict(zip(m.classes, P.tolist())))
    p_esc = out["escalate"][2].get("Y", 0.0)
    return {
        "category": out["category"][0], "category_conf": round(out["category"][1], 3),
        "urgency": urgency_rule(text, out["category"][0]) if urgency_rule(text, out["category"][0]) == "높음" else out["urgency"][0],
        "p_urgent": round(out["urgency"][2].get("높음", 0.0), 3),
        "escalate": p_esc >= 0.5, "p_escalate": round(p_esc, 3),
        "team": out["team"][0], "team_conf": round(out["team"][1], 3),
    }
