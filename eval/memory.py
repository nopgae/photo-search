"""메모리를 많이 쓰게 하는 사진을 보내며 서버의 최고 메모리(RSS)를 잰다. 결과: eval/results/memory.json"""
import io
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np
from PIL import Image

from eval.load import PORT, URL, footprint
from search.engine import ROOT


def picture(size: tuple[int, int], kind: str, mode: str = "RGB", noise: bool = False) -> bytes:
    out = io.BytesIO()
    im = Image.new(mode, size, "white" if mode == "RGB" else (9, 9, 9, 99))
    if noise:  # 단색보다 진짜 사진에 가깝게
        im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (size[1] // 16, size[0] // 16, 3), dtype=np.uint8)).resize(size)
    im.save(out, kind, **({"quality": 70, "progressive": True} if kind == "JPEG" else {}))
    return out.getvalue()


def main() -> None:
    server = subprocess.Popen([sys.executable, "-m", "search.api"], cwd=ROOT, env=os.environ | {"PORT": str(PORT)},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows: list[dict[str, Any]] = []
    try:
        for _ in range(300):
            try:
                httpx.get(f"{URL}/api/health")
                break
            except httpx.ConnectError:
                time.sleep(0.2)
        httpx.post(f"{URL}/api/search/image", files={"file": picture((500, 500), "JPEG")}, timeout=60)
        cases = [("33x200000 PNG", picture((33, 200_000), "PNG"), 1), ("33x200000 PNG", picture((33, 200_000), "PNG"), 16),
                 ("8000x5000 투명 PNG", picture((8000, 5000), "PNG", "RGBA"), 8),
                 ("4000x4000 투명 PNG (한도)", picture((4000, 4000), "PNG", "RGBA"), 16),
                 ("300x3000 PNG (비율 한도)", picture((300, 3000), "PNG"), 16),
                 ("8064x6048 JPEG (휴대폰 4,800만 화소)", picture((8064, 6048), "JPEG", noise=True), 16)]
        for name, body, users in cases:
            before = footprint(server.pid)["rss"]
            peak, stop = [before], threading.Event()

            def watch() -> None:
                while not stop.is_set():
                    out = subprocess.run(["ps", "-o", "rss=", "-p", str(server.pid)], capture_output=True, text=True).stdout
                    peak.append(round(int(out or 0) / 1024))
                    time.sleep(0.02)

            t = threading.Thread(target=watch)
            t.start()
            began = time.perf_counter()
            with ThreadPoolExecutor(users) as pool:
                codes = Counter(pool.map(lambda _: httpx.post(f"{URL}/api/search/image", files={"file": body}, timeout=100).status_code, range(users)))
            took = time.perf_counter() - began
            stop.set()
            t.join()
            rows.append({"사진": name, "KB": len(body) // 1000, "동시": users, "응답": {str(k): v for k, v in codes.items()},
                         "걸린 초": round(took, 2), "RSS MB 전": before, "RSS MB 최고": max(peak)})
            print(rows[-1])
    finally:
        server.terminate()
        server.wait(10)
    (ROOT / "eval/results/memory.json").write_text(json.dumps({"주의": "이 컴퓨터 안에서만 잰 값", "결과": rows}, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
