"""내 물건 사진으로 채점한다. 실행: .venv/bin/python -m eval.mine

data/mine/shop/01.jpg(가게 사진)와 data/mine/photo/01.jpg(내가 찍은 사진)처럼 이름이 같은 두 장이 한 짝이다.
가게 사진을 목록 800개에 더해 찾고, 그다음 자기 가게 사진만 빼고 다시 찾아 '목록에 없는 상품' 질문으로도 쓴다.
"""
import collections
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from eval.run import rate
from search.checks import BadInput, open_picture
from search.engine import ROOT, Engine, Floats, signal
from search.model import Vectors

MINE = Path(os.environ.get("MINE_DIR", ROOT / "data/mine"))
KINDS = {".jpg", ".jpeg", ".png", ".webp"}


def read(folder: Path, engine: Engine) -> dict[str, Vectors]:
    out: dict[str, Vectors] = {}
    for file in sorted(folder.iterdir()) if folder.is_dir() else []:
        if file.name.startswith("."):
            continue
        if file.suffix.lower() not in KINDS:
            print(f"건너뜀 {folder.name}/{file.name}: JPG, PNG, WebP가 아니에요.")
        elif file.stem in out:
            print(f"건너뜀 {folder.name}/{file.name}: 같은 번호가 이미 있어요.")
        else:
            try:
                out[file.stem] = engine.encoder.images([open_picture(file.read_bytes())])[0]
            except BadInput as error:
                print(f"건너뜀 {folder.name}/{file.name}: {error.message}")
    return out


def score(shop: Vectors, photo: Vectors, catalog: Vectors, how: str, sure: float, ask: float) -> dict[str, Any]:
    n = len(photo)
    own: Floats = photo @ shop.T
    everything: Floats = np.concatenate([own, photo @ catalog.T], axis=1)

    def said(s: Floats) -> list[str]:
        return ["찾았어요" if x >= sure else "혹시 이 상품인가요?" if x >= ask else "잘 모르겠어요" for x in signal(s, how)]

    rank = (everything > np.diag(own)[:, None]).sum(1)  # 정답보다 점수가 높은 상품 수
    rank_mine = (own > np.diag(own)[:, None]).sum(1)
    absent = everything.copy()
    absent[np.arange(n), np.arange(n)] = -1  # 자기 가게 사진만 뺀다
    here, gone = said(everything), said(absent)
    return {
        "짝": n, "목록 크기": everything.shape[1],
        "전체에서 1등이 정답": rate(rank == 0), "전체에서 5등 안에 정답": rate(rank < 5),
        "내 물건끼리만: 1등이 정답": rate(rank_mine == 0),
        "목록에 있을 때 답": {a: {"개수": c, "그중 1등이 정답": int(sum(h == a and r == 0 for h, r in zip(here, rank, strict=True)))}
                       for a, c in collections.Counter(here).items()},
        "목록에서 뺐을 때 답(잘 모르겠어요가 맞음)": dict(collections.Counter(gone)),
        "순위": (rank + 1).tolist(),
    }


def main() -> None:
    engine = Engine()
    shop, photo = read(MINE / "shop", engine), read(MINE / "photo", engine)
    pairs = sorted(shop.keys() & photo.keys())
    for alone in sorted(shop.keys() ^ photo.keys()):
        print(f"짝이 없음: {alone}")
    if len(pairs) < 2:
        raise SystemExit("짝이 2개보다 적어요. data/mine/shop과 data/mine/photo에 같은 이름으로 넣어 주세요.")
    cfg = engine.settings
    report = score(np.stack([shop[p] for p in pairs]), np.stack([photo[p] for p in pairs]), engine.photos,
                   cfg["image_signal"], cfg["image_threshold"], cfg["image_maybe"])
    report["순위"] = dict(zip(pairs, report["순위"], strict=True))
    (MINE / "결과.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if len(pairs) < 30:
        print(f"짝이 {len(pairs)}개라 구간이 넓어요. 30개를 권해요.")


if __name__ == "__main__":
    main()
