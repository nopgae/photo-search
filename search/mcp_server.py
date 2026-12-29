"""같은 찾기를 AI 도구(MCP)로 연다. 실행: .venv/bin/python -m search.mcp_server (표준 입출력)"""
import os
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from search.checks import MAX_BYTES, BadInput, open_picture
from search.engine import IMAGES, Engine

# AI가 아무 파일이나 열지 못하게 이 폴더 안의 사진만 받는다
PHOTO_DIR = Path(os.environ.get("PHOTO_DIR", IMAGES)).resolve()
server = MCPServer("photo-search")
_engine: Engine | None = None


def engine() -> Engine:
    global _engine
    _engine = _engine or Engine()
    return _engine


@server.tool()
def find_product(text: str = "", image_path: str = "") -> dict[str, Any]:
    """신발·가방·지갑 목록에서 상품을 찾는다. text(한국어나 영어)와 image_path 중 하나만 준다.

    image_path는 정해 둔 사진 폴더 안의 상대 경로다.
    status가 maybe이면 1등이 맞는지 손님에게 묻는다. not_sure이면 1등을 권하지 말고 후보를 보여 주며 되묻는다.
    둘 다 정답을 찾았다고 말하면 안 된다.
    """
    if bool(text.strip()) == bool(image_path):
        raise ToolError("text와 image_path 중 하나만 주세요.")
    if text.strip():
        if len(text) > 100:
            raise ToolError("글은 100자까지예요.")
        return engine().by_text(text.strip()).as_dict()
    try:
        file = (PHOTO_DIR / image_path).resolve()
        ok = file.is_relative_to(PHOTO_DIR) and file.is_file()
    except (OSError, ValueError):  # 너무 긴 이름, 널 문자
        ok = False
    if not ok:
        raise ToolError("사진 폴더 안에서 그 파일을 찾지 못했어요.")
    try:
        with file.open("rb") as fh:
            return engine().by_image(open_picture(fh.read(MAX_BYTES + 1))).as_dict()
    except BadInput as error:
        raise ToolError(error.message) from None


if __name__ == "__main__":
    server.run("stdio")
