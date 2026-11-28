"""
[7단계] 사진 분석 AI 준비 (PC에서 한 번 실행, 새 문서를 추가했을 때만 다시 실행)
  1) CLIP 이미지 모델·글자 모델을 내려받음 (data/models, 약 150MB)
  2) 사진 종류 설명 문장 → 벡터           → data/index/photo_type_vectors.json
  3) 매뉴얼·가이드 그림 전부 → 벡터 (그림 변환) → data/index/image_vectors.npz

실행:
  pip install onnxruntime tokenizers rapidocr_onnxruntime
  python step7_build_image_index.py
  python step7_build_image_index.py --test 사진폴더   ← 실제 사진으로 정확도 평가 (과제6)
      사진 파일 이름을 '종류_아무거나.jpg' 로 저장 (종류: display / label / port / board / other)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import image_ai
from figures import figure_image, load_figures

BASE = Path(__file__).parent
CATALOG = BASE / "data" / "manual_catalog.csv"
TEXT_FILE = "onnx/text_model_quantized.onnx"


def text_vectors(sentences):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(image_ai._download("tokenizer.json")))
    sess = ort.InferenceSession(str(image_ai._download(TEXT_FILE)), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    outs = [o.name for o in sess.get_outputs()]
    out_name = "text_embeds" if "text_embeds" in outs else outs[0]
    vecs = []
    for s in sentences:
        ids = np.array([tok.encode(s).ids], dtype=np.int64)
        feed = {"input_ids": ids}
        if "attention_mask" in names:
            feed["attention_mask"] = np.ones_like(ids)
        v = sess.run([out_name], feed)[0][0]
        vecs.append(v / np.linalg.norm(v))
    return vecs


def build_type_vectors(out_path=None):
    out_path = out_path or image_ai.TYPE_VEC
    print("① 사진 종류 설명 → 벡터")
    out = {}
    for key, (name, sentences, _) in image_ai.PHOTO_TYPES.items():
        out[key] = [v.tolist() for v in text_vectors(sentences)]
        print(f"   {name}: 문장 {len(sentences)}개")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out), encoding="utf-8")


def build_figure_vectors(out_path=None):
    """공개 매뉴얼 그림 → 벡터 (내부 문서 그림은 /admin 업로드 때 따로 변환)"""
    out_path = out_path or image_ai.FIG_VEC
    print("② 공개 매뉴얼 그림 → 벡터 (그림 변환)")
    with open(CATALOG, encoding="utf-8-sig") as f:
        manuals = [r for r in csv.DictReader(f) if (BASE / r["pdf_path"]).exists()]
    vecs, meta = [], []
    for m in manuals:
        figs = load_figures(m["manual_id"])
        items = [f for page in figs.values() for f in page]
        print(f"   {m['manual_name']}: 그림 {len(items)}개")
        for n, f in enumerate(items, 1):
            try:
                v = image_ai.embed_image(Image.open(figure_image(m["manual_id"], f["id"])))
            except Exception as e:
                print(f"     ⚠ {f['id']} 건너뜀: {e}")
                continue
            vecs.append(v)
            meta.append({"manual_id": m["manual_id"], "fig_id": f["id"],
                         "page": int(f["id"].split("-")[0]), "context": f["context"][:120]})
            if n % 50 == 0:
                print(f"     {n}/{len(items)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, vectors=np.array(vecs, dtype=np.float16),
                        meta=np.array(json.dumps(meta, ensure_ascii=False)))
    print(f"   저장: {out_path} (그림 {len(vecs)}개)")


def build_all(out_dir=None):
    """서버에서 호출: out_dir(Railway Volume)에 두 파일 생성"""
    build_type_vectors(out_dir / "photo_type_vectors.json" if out_dir else None)
    build_figure_vectors(out_dir / "public_image_vectors.npz" if out_dir else None)


def evaluate(folder: Path):
    """파일 이름 앞부분(종류)을 정답으로 사진 종류 판별 정확도 계산"""
    keys = list(image_ai.PHOTO_TYPES)
    conf = {a: {b: 0 for b in keys} for a in keys}
    rows = []
    for p in sorted(folder.iterdir()):
        truth = p.stem.split("_")[0].lower()
        if truth not in keys or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        r = image_ai.analyze_photo(p.read_bytes(), {m for m in _all_manuals()})
        conf[truth][r["type"]] += 1
        top = r["matches"][0] if r["matches"] else {}
        rows.append((p.name, truth, r["type"], r["conf"], r["text"][:30], top.get("manual_id"), top.get("page"), top.get("score")))
    total = sum(sum(v.values()) for v in conf.values())
    correct = sum(conf[k][k] for k in keys)
    print(f"\n사진 종류 판별 정확도: {correct}/{total} = {correct / max(total, 1):.1%}")
    print("혼동행렬 (행=정답, 열=예측):", "  ".join(keys))
    for k in keys:
        print(f"  {k:8s}", "  ".join(f"{conf[k][c]:>5}" for c in keys))
    out = BASE / "eval" / "image_eval.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", "pred", "conf", "ocr", "match_manual", "match_page", "match_score"])
        w.writerows(rows)
    print(f"사진별 결과: {out}")


def _all_manuals():
    with open(CATALOG, encoding="utf-8-sig") as f:
        return [r["manual_id"] for r in csv.DictReader(f)]


if __name__ == "__main__":
    if "--test" in sys.argv:
        evaluate(Path(sys.argv[sys.argv.index("--test") + 1]))
    else:
        build_type_vectors()
        build_figure_vectors()
        print("\n완료 → data/index/ 의 두 파일을 GitHub에 올리면 서버가 사용합니다.")
