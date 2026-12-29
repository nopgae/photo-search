"""이 컴퓨터 안에서만 여는 API. 실행: .venv/bin/python -m search.api"""
import os
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from search.checks import MAX_BYTES, BadInput, open_picture
from search.engine import IMAGES, ROOT, Engine, load_products

MAX_WAITING = 16  # 모델은 하나라서, 이보다 많이 밀리면 오래 기다리게 하지 않고 바로 거절한다
seats = threading.BoundedSemaphore(MAX_WAITING)


class TextQuery(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "engine"):  # 테스트는 작은 가짜를 미리 넣는다
        app.state.engine = Engine()
        app.state.engine.by_text("black shoes")  # 첫 손님이 준비 시간을 기다리지 않게
    yield


app = FastAPI(title="사진으로 상품 찾기", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "크기를 알 수 없는 요청이에요."}, 411)
        if int(length) > MAX_BYTES + 10_000:  # 다 받기 전에 막는다. 여유는 양식 포장 몫
            return JSONResponse({"detail": "사진이 너무 커요. 8MB까지 받을 수 있어요."}, 413)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@contextmanager
def seat() -> Iterator[None]:
    if not seats.acquire(blocking=False):
        raise HTTPException(503, "지금 찾는 사람이 많아요. 잠시 뒤에 다시 해 주세요.", {"Retry-After": "2"})
    try:
        yield
    finally:
        seats.release()


@app.exception_handler(BadInput)
async def bad_input(_: Request, error: BadInput) -> JSONResponse:
    return JSONResponse({"detail": error.message}, error.status)


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    engine: Engine = request.app.state.engine
    return {"ok": True, "products": len(engine.products), "device": engine.encoder.device}


@app.get("/api/samples")
def samples() -> list[dict[str, str]]:
    """눌러 볼 예시. 잘 되는 것을 고르지 않고 시험용 질문의 맨 앞에서 가져온다."""
    data = load_products()
    part = data["splits"]["test"]
    return [{"photo": f"/photos/{data['paths'][p['query']]}", "label": label}
            for group, label, n in (("catalog", "파는 상품", 4), ("unknown", "목록에 없는 상품", 2)) for p in part[group][:n]]


@app.post("/api/search/image")
def search_image(request: Request, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    with seat():
        picture = open_picture(file.file.read(MAX_BYTES + 1))
        return request.app.state.engine.by_image(picture).as_dict()


@app.post("/api/search/text")
def search_text(request: Request, query: TextQuery) -> dict[str, Any]:
    with seat():
        return request.app.state.engine.by_text(query.text).as_dict()


app.mount("/photos", StaticFiles(directory=IMAGES, check_dir=False), name="photos")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8790")))
