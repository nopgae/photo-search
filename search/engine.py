"""찾기 본체. API, MCP, 평가가 모두 이 파일의 같은 함수를 쓴다."""
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import numpy.typing as npt
from PIL import Image

from search.korean import to_english
from search.model import Encoder, Vectors

ROOT = Path(__file__).resolve().parent.parent
IMAGES, META, CACHE = ROOT / "data/images", ROOT / "data/meta", ROOT / "data/cache"
SETTINGS = META / "settings.json"
Floats = npt.NDArray[np.float32]


class Settings(TypedDict):
    use_extra: bool  # 목록에 상품마다 다른 각도 사진도 넣을지
    image_signal: str
    image_threshold: float  # 이 이상이면 찾았다고 한다
    image_maybe: float  # 이 이상이면 맞는지 되묻는다
    text_prefix: str
    text_threshold: float


@dataclass(frozen=True)
class Hit:
    id: str
    name: str
    kind: str
    color: str
    score: float
    image: str


@dataclass(frozen=True)
class Answer:
    status: Literal["found", "maybe", "not_sure"]
    message: str
    confidence: float  # 기준값과 비교한 숫자
    threshold: float
    results: list[Hit]
    query_english: str = ""
    unknown_words: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_products() -> dict[str, Any]:
    return json.loads((META / "products.json").read_text())


def load_settings() -> Settings:
    return json.loads(SETTINGS.read_text())


def signal(scores: Floats, how: str) -> Floats:
    """확신 정도. scores는 (질문, 상품) 점수표."""
    top = -np.partition(-scores, 1, axis=1)[:, :2]
    top.sort(axis=1)
    first, second = top[:, 1], top[:, 0]
    return {"top1": first, "margin": first - second, "sum": first + (first - second)}[how]


def product_scores(queries: Vectors, photos: Vectors, owner: npt.NDArray[np.int64], n: int) -> Floats:
    """사진마다의 점수에서 상품마다 가장 높은 점수를 고른다."""
    s = queries @ photos.T
    out = np.full((len(queries), n), -1.0, dtype=np.float32)
    for column, product in enumerate(owner):
        np.maximum(out[:, product], s[:, column], out=out[:, product])
    return out


def embed_files(encoder: Encoder, files: Sequence[Path], batch: int = 16) -> Vectors:
    parts = []
    for i in range(0, len(files), batch):
        pictures = []
        for f in files[i : i + batch]:
            with Image.open(f) as im:
                pictures.append(im.convert("RGB"))
        parts.append(encoder.images(pictures))
    return np.concatenate(parts)


class Engine:
    def __init__(self, encoder: Encoder | None = None, split: str = "test") -> None:
        data = load_products()
        self.settings = load_settings()
        self.paths: dict[str, str] = data["paths"]
        self.products: list[dict[str, Any]] = data["splits"][split]["catalog"]
        self.encoder = encoder or Encoder()
        photos = [(n, i) for n, p in enumerate(self.products) for i in [p["main"], *(p["extra"] if self.settings["use_extra"] else [])]]
        self.owner = np.array([n for n, _ in photos])
        self.photos = self._index([i for _, i in photos], split)

    def _index(self, ids: list[str], split: str) -> Vectors:
        file = CACHE / f"index-{split}.npz"
        if file.exists():
            saved = np.load(file)
            if saved["ids"].tolist() == ids:
                return saved["photos"]
        photos = embed_files(self.encoder, [IMAGES / self.paths[i] for i in ids])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(file, ids=np.array(ids), photos=photos)
        return photos

    def _hits(self, scores: Floats, k: int) -> list[Hit]:
        hits = []
        for i in np.argsort(-scores, kind="stable")[:k]:
            p = self.products[i]
            hits.append(Hit(p["id"], p["name"], p["kind"], p["color"], round(float(scores[i]), 4), f"/photos/{self.paths[p['main']]}"))
        return hits

    def by_image(self, picture: Image.Image, k: int = 5) -> Answer:
        scores = product_scores(self.encoder.images([picture]), self.photos, self.owner, len(self.products))
        sure = float(signal(scores, self.settings["image_signal"])[0])
        limit = self.settings["image_threshold"]
        status: Literal["found", "maybe", "not_sure"]
        if sure >= limit:
            status, message = "found", "이 상품으로 보여요."
        elif sure >= self.settings["image_maybe"]:
            status, message = "maybe", "비슷하지만 확실하지 않아요. 맞는지 봐 주세요."
        else:
            status, message = "not_sure", "딱 맞는 상품인지 모르겠어요. 비슷한 순서로 보여 드려요."
        return Answer(status, message, round(sure, 4), limit, self._hits(scores[0], k))

    def by_text(self, words: str, k: int = 5) -> Answer:
        limit = self.settings["text_threshold"]
        q = to_english(words)
        if not q.english:
            return Answer("not_sure", "아는 상품 말이 없어서 찾지 못했어요. 다른 말로 적어 주세요.", 0.0, limit, [], "", q.unknown)
        scores = product_scores(self.encoder.texts([self.settings["text_prefix"] + q.english]), self.photos, self.owner, len(self.products))
        sure = float(scores[0].max())
        found = sure >= limit and not q.unknown
        if found:
            message = "이런 상품이 있어요."
        elif q.unknown:
            message = f"모르는 말이 있어요: {', '.join(q.unknown)}. 아는 말로만 찾았어요."
        else:
            message = "맞는 상품이 있는지 모르겠어요. 비슷한 순서로 보여 드려요."
        return Answer("found" if found else "not_sure", message, round(sure, 4), limit, self._hits(scores[0], k), q.english, q.unknown)
