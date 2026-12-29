"""진짜 크롬(창 없이)으로 화면을 확인하고 docs/에 찍는다. 실행: python -m tests.browser"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from playwright.sync_api import ConsoleMessage, Page, expect, sync_playwright

from search.engine import IMAGES, ROOT, load_products

URL = "http://127.0.0.1:8798"
DOCS = ROOT / "docs"


def no_side_scroll(page: Page) -> None:
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "가로로 넘침"


def listen(page: Page, problems: list[str]) -> None:
    def console(m: ConsoleMessage) -> None:
        if m.type in ("error", "warning"):
            problems.append(m.text)

    page.on("console", console)
    page.on("pageerror", lambda e: problems.append(str(e)))


def shot(page: Page, name: str) -> None:
    page.evaluate("document.activeElement.blur()")  # 키보드 초점 테두리가 고른 표시로 보이지 않게
    page.evaluate("Promise.all([...document.querySelectorAll('ol img, #samples img')].map(i => i.decode()))")
    page.screenshot(path=DOCS / f"{name}.png", full_page=True)


def walk(page: Page, problems: list[str]) -> None:
    status = page.locator("#status")
    page.goto(URL)
    expect(page.locator("#samples button")).to_have_count(6)
    # 키보드만으로: 첫 Tab은 사진 고르기, 다음은 글 칸
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.id") == "file"
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.id") == "text"
    page.keyboard.type("검은색 운동화 있어요?")
    page.keyboard.press("Enter")
    expect(status).to_have_attribute("data-state", "found")
    expect(page.locator("ol li")).to_have_count(5)
    shot(page, "text")
    page.fill("#text", "노트북")
    page.keyboard.press("Enter")
    expect(status).to_have_attribute("data-state", "not_sure")
    expect(page.locator("ol li")).to_have_count(0)
    # 예시 사진도 키보드로
    page.locator("#samples button").first.focus()
    page.keyboard.press("Enter")
    expect(page.locator("ol li")).to_have_count(5)
    # 답이 정해져 있는 사진: 목록의 대표 사진 그대로
    data = load_products()
    catalog = data["splits"]["test"]["catalog"]
    page.set_input_files("#file", IMAGES / data["paths"][catalog[0]["main"]])
    expect(status).to_have_attribute("data-state", "found")
    expect(page.locator("ol li").first).to_contain_text(catalog[0]["id"])
    # 끌어다 놓기: 목록에 없는 상품
    photo = data["paths"][data["splits"]["test"]["unknown"][0]["query"]]
    page.evaluate("""async (src) => {
      const t = new DataTransfer();
      t.items.add(new File([await (await fetch(src)).blob()], 'a.jpg', { type: 'image/jpeg' }));
      document.getElementById('drop').dispatchEvent(new DragEvent('drop', { dataTransfer: t, bubbles: true, cancelable: true }));
    }""", f"/photos/{photo}")
    expect(status).to_have_attribute("data-state", "not_sure")
    expect(page.locator("ol li")).to_have_count(5)
    no_side_scroll(page)
    shot(page, "not-sure")
    # 되묻는 상태: 시험용 질문을 앞에서부터 보내 처음 되묻는 것
    for p in catalog:
        photo_file = IMAGES / data["paths"][p["query"]]
        if httpx.post(f"{URL}/api/search/image", files={"file": photo_file.read_bytes()}).json()["status"] == "maybe":
            break
    page.set_input_files("#file", photo_file)
    expect(status).to_have_attribute("data-state", "maybe")
    expect(status).to_contain_text("혹시 이 상품인가요?")
    no_side_scroll(page)
    shot(page, "maybe")
    assert not problems, problems
    # 깨진 파일: 서버가 415로 거절하고 화면이 이유를 말한다 (크롬은 거절된 요청을 콘솔에 적으므로 이 뒤는 따로 센다)
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        f.write(b"not a photo")
        f.flush()
        page.set_input_files("#file", f.name)
        expect(status).to_have_attribute("data-state", "error")
        expect(status).to_contain_text("JPG, PNG, WebP")
    left = [p for p in problems if "415" not in p]
    assert not left, left


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "search.api"], cwd=ROOT, env=os.environ | {"PORT": URL.rsplit(":", 1)[1]},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                httpx.get(f"{URL}/api/health")
                break
            except httpx.ConnectError:
                time.sleep(0.2)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            for name, width, height in (("wide", 1280, 900), ("phone", 390, 844)):
                page = browser.new_page(viewport={"width": width, "height": height}, locale="ko-KR")
                problems: list[str] = []
                listen(page, problems)
                walk(page, problems)
                for kind in ("text", "maybe", "not-sure"):
                    Path(DOCS / f"{kind}.png").replace(DOCS / f"{kind}-{name}.png")
                page.close()
                print(name, "확인함")
            browser.close()
    finally:
        server.terminate()
        server.wait(10)


if __name__ == "__main__":
    main()
