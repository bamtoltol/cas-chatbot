"""
문장 의미 벡터 AI (허깅페이스 intfloat/multilingual-e5-small, ONNX 압축본)
- 문장 → 숫자 384개(의미 벡터). 표현이 달라도 뜻이 비슷하면 벡터가 가까움
- 외부 API 없이 서버 안에서 실행 (약 118MB, 처음 한 번 내려받음)
"""
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent
MODEL_DIR = BASE / "data" / "models" / "e5"
HF = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"
FILES = {"model": "onnx/model_quantized.onnx", "tokenizer": "tokenizer.json"}
MAX_TOKENS = 128

_lock = threading.Lock()
_state = {}


def _download(rel):
    path = MODEL_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  문장 모델 내려받는 중: {rel} (처음 한 번)")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(HF + rel, tmp)
        tmp.replace(path)
    return path


def _load():
    with _lock:
        if "sess" not in _state:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(_download(FILES["tokenizer"])))
            tok.enable_truncation(MAX_TOKENS)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            sess = ort.InferenceSession(str(_download(FILES["model"])), opts, providers=["CPUExecutionProvider"])
            _state.update(tok=tok, sess=sess, inputs=[i.name for i in sess.get_inputs()])
    return _state


def embed(texts):
    """문장 목록 → (N, 384) 정규화된 의미 벡터. e5 규칙: 앞에 'query: ' 붙이고 평균 풀링"""
    if isinstance(texts, str):
        texts = [texts]
    st = _load()
    out = []
    for t in texts:
        enc = st["tok"].encode("query: " + (t or "").strip())
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in st["inputs"]:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = st["sess"].run(None, feed)[0][0]                 # (토큰 수, 384)
        m = mask[0][:, None].astype(np.float32)
        v = (hidden * m).sum(0) / m.sum()
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(out, dtype=np.float32)


def ready() -> bool:
    return "sess" in _state


def warmup():
    try:
        _load()
        embed("저울이 안 켜져요")
        print("✓ 문장 의미 AI(e5) 준비 완료")
    except Exception as e:
        print(f"⚠ 문장 의미 AI 준비 실패 (규칙 이관으로 동작): {e}")
