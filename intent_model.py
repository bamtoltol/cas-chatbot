"""
문의 분류 모델 (Intent Classification) - Gemini와 별개로 서버에서 직접 학습·실행하는 AI 모델

- 문의 유형 4종: 사용법 / 에러·고장 / A/S·부품 / 기타
- 긴급도 3단계: 높음 / 보통 / 낮음
- 방식: 글자 n-gram(1~3글자 조각) + 다항 나이브 베이즈(Multinomial Naive Bayes)
  · 한국어는 띄어쓰기·조사·오타가 다양해서 단어 대신 '글자 조각'을 특징으로 씀
    (예: "영점이안잡혀요" → "영점", "점이", "안잡", "잡혀" ...)
  · 학습 데이터: data/intent_train.csv (문장, 유형, 긴급도)
- 외부 AI 호출이 없어 무료이고 1ms 안에 결과가 나옴
"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
TRAIN_CSV = BASE / "data" / "intent_train.csv"
MODEL_JSON = BASE / "data" / "intent_model.json"
NGRAM = (1, 3)
ALPHA = 0.5   # 라플라스 스무딩 (처음 보는 글자 조각에 대한 보정)


def features(text: str):
    """문장 → 글자 n-gram 목록. 영문은 소문자, 공백은 하나로"""
    t = re.sub(r"\s+", " ", text.lower().strip())
    t = f" {t} "
    feats = []
    for n in range(NGRAM[0], NGRAM[1] + 1):
        feats += [t[i:i + n] for i in range(len(t) - n + 1) if t[i:i + n].strip()]
    return feats


class NaiveBayes:
    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.prior = {}
        self.counts = {c: Counter() for c in self.classes}
        vocab = set()
        for text, c in zip(texts, labels):
            f = features(text)
            self.counts[c].update(f)
            vocab.update(f)
        n = len(labels)
        for c in self.classes:
            self.prior[c] = math.log(labels.count(c) / n)
        self.vocab_size = len(vocab)
        self.total = {c: sum(self.counts[c].values()) for c in self.classes}
        return self

    def predict_proba(self, text):
        f = features(text)
        scores = {}
        for c in self.classes:
            denom = self.total[c] + ALPHA * self.vocab_size
            s = self.prior[c]
            cc = self.counts[c]
            for x in f:
                s += math.log((cc.get(x, 0) + ALPHA) / denom)
            scores[c] = s
        m = max(scores.values())
        exp = {c: math.exp(s - m) for c, s in scores.items()}
        z = sum(exp.values())
        return {c: v / z for c, v in exp.items()}

    def predict(self, text):
        p = self.predict_proba(text)
        best = max(p, key=p.get)
        return best, p[best]

    def to_dict(self):
        return {"classes": self.classes, "prior": self.prior, "counts": {c: dict(v) for c, v in self.counts.items()},
                "vocab_size": self.vocab_size, "total": self.total}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.classes, m.prior, m.vocab_size, m.total = d["classes"], d["prior"], d["vocab_size"], d["total"]
        m.counts = {c: Counter(v) for c, v in d["counts"].items()}
        return m


def load_data(path=TRAIN_CSV):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["category"] for r in rows], [r["urgency"] for r in rows]


def train_and_save():
    texts, cats, urgs = load_data()
    model = {"category": NaiveBayes().fit(texts, cats).to_dict(),
             "urgency": NaiveBayes().fit(texts, urgs).to_dict(),
             "n_train": len(texts)}
    MODEL_JSON.write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    return model


# 긴급도 규칙: '영업이 멈추는 상황'을 나타내는 표현이 있으면 높음, 없으면 문의 유형별 기본값
URGENT_WORDS = ["안 켜", "안켜", "부팅", "멈췄", "멈춰", "판매가 안", "판매를 못", "영업", "장사", "급하", "급해", "당장",
                "계량이 안", "무게가 이상", "중량이 이상", "0으로 안", "날아갔", "사라졌", "adm", "amd", "zero range",
                "영점이 안", "영점 안", "라벨이 안 나", "인쇄를 안", "인쇄가 안", "꺼졌다", "파란 화면", "화면이 안"]
DEFAULT_URGENCY = {"사용법": "낮음", "기타": "낮음", "에러·고장": "보통", "A/S·부품": "보통"}


def urgency_rule(text: str, category: str) -> str:
    t = text.lower()
    if any(w in t for w in URGENT_WORDS):
        return "높음"
    return DEFAULT_URGENCY.get(category, "보통")


_models = None


def classify(text: str) -> dict:
    """문의 문장 → {"category", "category_conf", "urgency", "urgency_conf"}"""
    global _models
    if _models is None:
        if not MODEL_JSON.exists():
            train_and_save()
        d = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        _models = (NaiveBayes.from_dict(d["category"]), NaiveBayes.from_dict(d["urgency"]))
    cat, cp = _models[0].predict(text)
    return {"category": cat, "category_conf": round(cp, 3), "urgency": urgency_rule(text, cat)}
