"""개발용과 시험용에 걸친 거의 같은 사진을 찾아, 시험용에서 빼고 다시 잰다. 결과: eval/results/variants.json

여백을 자르고 48x48로 맞춘 회색 사진의 상관을 본다(좌우 뒤집기 포함). 색만 다른 같은 모델도 잡힌다.
"""
import json
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from eval.run import OUT, rate
from search.engine import CACHE, IMAGES, load_products

LIMIT = 0.97


def look(photo: str) -> tuple[npt.NDArray[np.float32], float]:
    with Image.open(IMAGES / photo) as opened:
        im = opened.convert("RGB")
    a = np.asarray(im).astype(int)
    edge = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), 0)
    seen = np.abs(a - edge).max(2) > 18
    ys, xs = np.where(seen.any(1))[0], np.where(seen.any(0))[0]
    box = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1) if len(ys) > 4 and len(xs) > 4 else (0, 0, *im.size)
    g = np.asarray(im.crop(box).resize((48, 48), Image.Resampling.LANCZOS), dtype=np.float32).mean(2)
    g = g - g.mean()
    return g / (np.linalg.norm(g) + 1e-6), (box[2] - box[0]) / (box[3] - box[1])


def main() -> None:
    data = load_products()
    rows = [(s, part, n, i) for s, parts in data["splits"].items() for part, ps in parts.items() for n, p in enumerate(ps)
            for i in [p["main"], p["query"], *p["extra"]]]
    looks = [look(data["paths"][r[3]]) for r in rows]
    gray, ratio = np.stack([x[0] for x in looks]), np.array([x[1] for x in looks])
    flat, flipped = gray.reshape(len(rows), -1), gray[:, :, ::-1].reshape(len(rows), -1)
    dev = np.array([r[0] == "dev" for r in rows])
    test = np.array([r[0] == "test" and r[1] == "catalog" for r in rows])
    same = np.maximum(flat[test] @ flat[dev].T, flat[test] @ flipped[dev].T) >= LIMIT
    same &= np.abs(np.log(ratio[test][:, None] / ratio[dev][None])) < 0.12
    catalog = data["splits"]["test"]["catalog"]
    drop = np.zeros(len(catalog), dtype=bool)
    drop[[r[2] for r, hit in zip([r for r, t in zip(rows, test, strict=True) if t], same.any(1), strict=True) if hit]] = True

    scores = np.load(CACHE / "eval-test-query.npz")["v"] @ np.load(CACHE / "eval-test-main.npz")["v"].T
    order, truth = np.argsort(-scores, axis=1, kind="stable"), np.arange(len(catalog))[:, None]
    families = np.array([p["family"] for p in catalog])
    report: dict[str, Any] = {"기준 상관": LIMIT, "뺀 상품": int(drop.sum()), "뺀 상품 번호": [p["id"] for p, x in zip(catalog, drop, strict=True) if x]}
    for name, keep in (("그대로", np.ones(len(catalog), dtype=bool)), ("뺀 뒤", ~drop)):
        report[name] = {f"recall@{k}": rate((order[keep, :k] == truth[keep]).any(1), families[keep]) for k in (1, 5)}
    (OUT / "variants.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
