"""이 컴퓨터 안의 부하 시험. 서버를 직접 켜고, 재고, 끈다. 실제 손님 요청이 아니다."""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np

from search.engine import IMAGES, ROOT, load_products

PORT = 8799
URL = f"http://127.0.0.1:{PORT}"


def footprint(pid: int) -> dict[str, float]:
    """macOS의 실제 사용량(GPU가 쓰는 메모리 포함)과 RSS, 단위 MB."""
    rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=True).stdout) / 1024
    text = subprocess.run(["footprint", "-f", "bytes", str(pid)], capture_output=True, text=True).stdout
    line = next((x for x in text.splitlines() if "Footprint:" in x), "")
    size = float(line.split("Footprint:")[1].split()[0]) / 1e6 if line else float("nan")
    return {"rss": round(rss), "footprint": round(size)}


def run(photos: list[bytes], users: int, seconds: float) -> dict[str, Any]:
    stop = time.perf_counter() + seconds
    done: list[tuple[int, float]] = []
    lock = threading.Lock()

    def user(n: int) -> None:
        with httpx.Client(base_url=URL, timeout=60) as c:
            i = n
            while time.perf_counter() < stop:
                t = time.perf_counter()
                r = c.post("/api/search/image", files={"file": ("p.jpg", photos[i % len(photos)])})
                took = (time.perf_counter() - t) * 1000
                with lock:
                    done.append((r.status_code, took))
                i += users
                if r.status_code == 503:
                    time.sleep(0.2)  # 거절당하면 잠깐 쉬었다가 다시

    began = time.perf_counter()
    with ThreadPoolExecutor(users) as pool:
        for f in [pool.submit(user, n) for n in range(users)]:
            f.result()
    span = time.perf_counter() - began
    ok = [t for s, t in done if s == 200]
    codes = sorted({s for s, _ in done})
    return {"동시 요청": users, "성공": len(ok), "거절(503)": sum(s == 503 for s, _ in done), "그 밖의 오류": sum(s not in (200, 503) for s, _ in done),
            "초당 성공": round(len(ok) / span, 1), "p50 ms": round(float(np.percentile(ok, 50))), "p95 ms": round(float(np.percentile(ok, 95))), "코드": codes}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", default="mps")
    a.add_argument("--seconds", type=float, default=6)
    args = a.parse_args()
    data = load_products()
    photos = [(IMAGES / data["paths"][p["query"]]).read_bytes() for p in data["splits"]["test"]["catalog"][:200]]
    server = subprocess.Popen([sys.executable, "-m", "search.api"], cwd=ROOT, env=os.environ | {"PORT": str(PORT), "DEVICE": args.device},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        began = time.perf_counter()
        while True:
            try:
                assert httpx.get(f"{URL}/api/health").json()["device"] == args.device
                break
            except httpx.ConnectError:
                if server.poll() is not None or time.perf_counter() - began > 60:
                    raise SystemExit("서버가 켜지지 않음") from None
                time.sleep(0.2)
        report: dict[str, Any] = {"주의": "이 컴퓨터 안에서만 잰 값. 다른 작업도 함께 돌고 있었다. 실제 손님 요청이 아니다.",
                                  "기계": f"{platform.machine()} {platform.mac_ver()[0]}", "장치": args.device, "평균 부하(시작)": os.getloadavg()[0],
                                  "켜지는 데 걸린 초": round(time.perf_counter() - began, 1), "메모리 MB(시작)": footprint(server.pid)}
        run(photos, 1, 2)  # 몸풀기
        report["결과"] = [run(photos, n, args.seconds) for n in (1, 2, 4, 8, 16, 32)]
        with httpx.Client(base_url=URL) as c:
            took = []
            for n in range(60):
                t = time.perf_counter()
                c.post("/api/search/text", json={"text": ("검은색 운동화", "brown leather boots")[n % 2]}).raise_for_status()
                took.append((time.perf_counter() - t) * 1000)
        report["글 찾기 1명씩 ms"] = {"p50": round(float(np.percentile(took, 50)), 1), "p95": round(float(np.percentile(took, 95)), 1)}
        report["메모리 MB(끝)"] = footprint(server.pid)
    finally:
        server.terminate()
        server.wait(10)
    (ROOT / f"eval/results/load-{args.device}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
