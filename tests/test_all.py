import asyncio
import io
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from eval import mine
from eval.run import rate
from search import api
from search.checks import MAX_BYTES, BadInput, open_picture
from search.engine import IMAGES, META, ROOT, Answer, Engine, load_products, product_scores, signal
from search.korean import to_english
from search.model import MODEL_DIR

DATA = load_products()
ready = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists() or not IMAGES.exists(), reason="모델이나 사진이 없음")


def picture(size: tuple[int, int] = (64, 64), kind: str = "JPEG", mode: str = "RGB") -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, "red" if mode == "RGB" else (0, 0, 0, 0)).save(out, kind)
    return out.getvalue()


def deep_gray() -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.full((64, 64), 30_000, dtype=np.uint16)).save(out, "PNG")
    return out.getvalue()


# 나눔: 새는 곳이 없는지
def test_no_leak() -> None:
    sides = {s: [p for part in v.values() for p in part] for s, v in DATA["splits"].items()}
    for key in ("family", "id"):
        assert not {p[key] for p in sides["dev"]} & {p[key] for p in sides["test"]}
    for s, v in DATA["splits"].items():
        assert not {p["family"] for p in v["catalog"]} & {p["family"] for p in v["unknown"]}, s
    photos = [i for v in sides.values() for p in v for i in {p["main"], p["query"], *p["extra"]}]
    assert len(photos) == len(set(photos)), "같은 사진이 두 상품에 쓰임"
    assert all(p["main"] != p["query"] for v in sides.values() for p in v)
    phone = json.loads((META / "phone.json").read_text())["splits"]
    assert not {r["id"] for r in phone["dev"]} & {r["id"] for r in phone["test"]}


# 점수
def test_scores() -> None:
    q = np.array([[1, 0]], dtype=np.float32)
    photos = np.array([[0.2, 0], [0.9, 0], [0.5, 0]], dtype=np.float32)
    s = product_scores(q, photos, np.array([0, 0, 1]), 2)
    assert s[0] == pytest.approx([0.9, 0.5])
    assert signal(s, "top1")[0] == pytest.approx(0.9)
    assert signal(s, "margin")[0] == pytest.approx(0.4)
    assert signal(s, "sum")[0] == pytest.approx(1.3)
    r = rate(np.array([True, False] * 50))
    assert r["value"] == 0.5 and r["low"] is not None and 0.38 < r["low"] < 0.5


# 한국어
@pytest.mark.parametrize(("ko", "en", "unknown"), [
    ("검은색 운동화 있어요?", "black sneakers", []),
    ("운동화 검정", "black sneakers", []),
    ("여행용 가방", "suitcase", []),
    ("여자 가죽 부츠", "women's leather boots", []),
    ("노트북", "", ["노트북"]),
    ("빨간색", "", []),
    ("방수 부츠", "boots", ["방수"]),
    ("red boots", "red boots", []),
])
def test_korean(ko: str, en: str, unknown: list[str]) -> None:
    q = to_english(ko)
    assert (q.english, q.unknown) == (en, unknown)


# 사진 확인
@pytest.mark.parametrize(("body", "status"), [
    (b"", 400), (b"hello", 415), (picture(kind="GIF"), 415), (b"\xff" * (MAX_BYTES + 1), 413),
    (picture((8, 8)), 422), (picture((300, 300))[:700], 422), (picture((8000, 6000), "PNG"), 413),
    (picture((33, 200_000), "PNG"), 422), (picture((4100, 4000), "PNG"), 413), (deep_gray(), 415),
    (b"<svg xmlns='http://www.w3.org/2000/svg'/>", 415),
])
def test_bad_picture(body: bytes, status: int) -> None:
    with pytest.raises(BadInput) as e:
        open_picture(body)
    assert e.value.status == status


def test_clear_png_gets_white() -> None:
    assert open_picture(picture(kind="PNG", mode="RGBA")).getpixel((5, 5)) == (255, 255, 255)


def test_big_phone_photo_is_shrunk() -> None:
    assert open_picture(picture((5712, 4284))).size == (1024, 768)  # 2,400만 화소 휴대폰 사진은 받는다
    out = io.BytesIO()
    exif = Image.Exif()
    exif[0x112] = 6
    Image.new("RGB", (400, 200)).save(out, "JPEG", exif=exif)
    assert open_picture(out.getvalue()).size == (200, 400)


# 내 사진 채점
def test_mine_scoring() -> None:
    shop = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    photo = np.array([[1, 0, 0], [0, 0.1, 0.9]], dtype=np.float32)
    r = mine.score(shop, photo, np.array([[0, 0, 1]], dtype=np.float32), "top1", 0.95, 0.8)
    assert r["순위"] == [1, 2] and r["목록 크기"] == 3
    assert r["내 물건끼리만: 1등이 정답"]["value"] == 1
    assert r["목록에 있을 때 답"] == {"찾았어요": {"개수": 1, "그중 1등이 정답": 1}, "혹시 이 상품인가요?": {"개수": 1, "그중 1등이 정답": 0}}
    assert r["목록에서 뺐을 때 답(잘 모르겠어요가 맞음)"] == {"잘 모르겠어요": 1, "혹시 이 상품인가요?": 1}


# API (모델 대신 가짜)
class Fake:
    products: list[dict[str, Any]] = []

    class encoder:
        device = "none"

    def by_image(self, im: Image.Image) -> Answer:
        return Answer("not_sure", "몰라요", 0.1, 0.5, [])

    def by_text(self, text: str) -> Answer:
        return Answer("found", text, 0.9, 0.5, [])


@pytest.fixture
def client() -> Iterator[TestClient]:
    api.app.state.engine = Fake()
    with TestClient(api.app, base_url="http://127.0.0.1") as c:
        yield c
    del api.app.state.engine


def test_api(client: TestClient) -> None:
    assert client.post("/api/search/image", files={"file": picture()}).json()["status"] == "not_sure"
    assert client.post("/api/search/image", files={"file": b"x"}).status_code == 415
    assert client.post("/api/search/image", files={"file": b"x" * (MAX_BYTES + 20_000)}).status_code == 413
    assert client.post("/api/search/image").status_code == 422
    assert client.post("/api/search/text", json={"text": " 부츠 "}).json()["message"] == "부츠"
    for bad in ("", "   ", "가" * 101):
        assert client.post("/api/search/text", json={"text": bad}).status_code == 422
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/photos/../../search/api.py").status_code == 404


def test_api_full(client: TestClient) -> None:
    for _ in range(api.MAX_WAITING):
        assert api.seats.acquire(blocking=False)
    try:
        r = client.post("/api/search/text", json={"text": "부츠"})
        assert r.status_code == 503 and r.headers["Retry-After"] == "2"
    finally:
        for _ in range(api.MAX_WAITING):
            api.seats.release()
    assert client.post("/api/search/text", json={"text": "부츠"}).status_code == 200


# 진짜 모델
@ready
def test_real_model() -> None:
    engine = Engine()
    p = engine.products[0]
    with Image.open(IMAGES / engine.paths[p["main"]]) as im:
        a = engine.by_image(im)
    assert a.status == "found" and a.results[0].id == p["id"]
    assert engine.by_image(Image.new("RGB", (200, 200), "green")).status == "not_sure"
    assert engine.by_text("노트북").results == []
    engine.settings["image_threshold"], engine.settings["image_maybe"] = 9.0, 0.1
    assert engine.by_image(Image.new("RGB", (200, 200), "green")).status == "maybe"
    assert engine.by_text("방수 부츠").status == "not_sure"
    assert len(engine.by_text("검은 부츠").results) == 5


@ready
def test_mcp() -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go() -> None:
        params = StdioServerParameters(command=sys.executable, args=["-m", "search.mcp_server"], cwd=ROOT, env=dict(os.environ))
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            assert [t.name for t in (await s.list_tools()).tools] == ["find_product"]

            async def call(**args: str) -> Any:
                return await s.call_tool("find_product", args)

            ok = await call(image_path=DATA["paths"][DATA["splits"]["test"]["catalog"][0]["main"]])
            body = json.loads(ok.content[0].text)
            assert body["status"] == "found" and body["results"][0]["id"] == DATA["splits"]["test"]["catalog"][0]["id"]
            assert json.loads((await call(text="노트북")).content[0].text)["status"] == "not_sure"
            for bad in ({"image_path": "../meta/products.json"}, {"image_path": "/etc/hosts"}, {"image_path": "a" * 5000}, {"image_path": "a\0b"}, {}, {"text": "a", "image_path": "b"}):
                assert (await call(**bad)).is_error, bad

    asyncio.run(go())


def test_docs_match_results() -> None:
    """문서의 숫자표가 결과 파일에서 뽑은 것과 같은지."""
    from eval.table import END, START, table

    readme = Path(ROOT / "README.md").read_text()
    assert readme.split(START)[1].split(END)[0].strip() == table().strip()
