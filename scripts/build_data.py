"""ABO(Amazon Berkeley Objects, CC BY 4.0)에서 상품을 고르고 나눈다. 사진은 받기만 하고 커밋하지 않는다.

순서: fetch-meta → pick → fetch-candidates → people.swift → split. 이미 나눈 것을 쓰려면 fetch 하나면 된다.
"""
import argparse
import collections
import csv
import gzip
import html
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW, IMAGES, META = ROOT / "data/raw", ROOT / "data/images", ROOT / "data/meta"
BASE = "https://amazon-berkeley-objects.s3.amazonaws.com"
PHONE_DIR = Path(os.environ.get("PHONE_DIR", ROOT.parent / "clothing-dataset"))
SEED = 20261229
TYPES = {"SHOES", "BOOT", "SANDAL", "HANDBAG", "BACKPACK", "SUITCASE", "WALLET"}
SHARED_LIMIT = 40  # 이보다 많은 등록에 붙은 사진은 크기표·로고로 보고 뺀다
CATALOG, UNKNOWN = 800, 250  # 나눔마다: 파는 상품 / 목록에 없는 상품
OTHERS = 4
NEAR = 6  # 64비트 dHash에서 이만큼 이하로 다르면 모양이 거의 같다
SAME_PIXELS = 6.0  # 32x32로 줄인 색의 평균 차이(0~255). 다른 상품끼리는 이것까지 작아야 같은 사진으로 본다

# 이름·분류에서 종류를 정하는 규칙. 위에서부터 먼저 맞는 것 하나.
KINDS: list[tuple[str, str]] = [
    ("backpack", r"back ?pack|rucksack|daypack"),
    ("suitcase", r"suitcase|luggage|carry-?on|trolley|spinner|checked bag"),
    ("wallet", r"wallet|card (?:holder|case)|purse organi"),
    ("clutch", r"clutch"),
    ("handbag", r"hand ?bag|tote|shoulder bag|cross-?body|satchel|hobo|sling bag"),
    ("boot", r"\bboots?\b|bootie"),
    ("sandal", r"sandal|flip-?flop|slide|thong|floater"),
    ("slipper", r"slipper"),
    ("loafer", r"loafer|moccas"),
    ("sneaker", r"sneaker|running shoe|trainer|walking shoe|sports shoe"),
    ("heel", r"pump|high heel|stiletto|court shoe"),
    ("flat", r"ballet|ballerina|\bflats?\b"),
    ("formal shoe", r"formal|oxford|derby|brogue"),
]
COLORS = {"gray": "grey", "multicolor": "multi", "multicolour": "multi", "off-white": "white"}
KEEP_COLORS = {"black", "brown", "blue", "grey", "white", "beige", "red", "green", "pink", "yellow", "purple", "silver", "gold", "orange"}


def english(d: dict[str, Any], key: str) -> str:
    for x in d.get(key) or []:
        if x.get("language_tag", "en").startswith("en") and x.get("value"):
            return html.unescape(str(x["value"])).strip()
    return ""


def color_of(d: dict[str, Any]) -> str:
    for x in d.get("color") or []:
        if x.get("language_tag", "").startswith("en"):
            c = (x.get("standardized_values") or [x.get("value", "")])[0].strip().lower()
            c = COLORS.get(c, c)
            return c if c in KEEP_COLORS else ""
    return ""


def kind_of(d: dict[str, Any]) -> str:
    # 이름을 먼저 보고, 이름으로 안 되면 판매 분류를 본다
    for text in (english(d, "item_name"), english(d, "style"), " ".join((n.get("node_name") or "") for n in d.get("node") or [])):
        for kind, pattern in KINDS:
            if re.search(pattern, text, re.I):
                return kind
    return ""


def family_keys(d: dict[str, Any]) -> list[str]:
    """같은 모델의 색·크기만 다른 등록을 한 묶음으로 잡을 열쇠."""
    brand = re.sub(r"^amazon brand\s*[-:]\s*", "", english(d, "brand").lower())
    keys = []
    if m := english(d, "model_name").lower():
        keys.append(f"m|{brand}|{m}")
    if (n := d.get("model_number")) and n[0].get("value"):
        color = english(d, "color").lower()
        number = str(n[0]["value"]).lower()
        number = number.replace(color, "") if color else number
        if len(number) >= 4:
            keys.append(f"n|{brand}|{number.strip()}")
    return keys


class Groups:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: str, b: str) -> None:
        a, b = sorted((self.find(a), self.find(b)))
        self.parent[b] = a


def fetch_meta() -> None:
    (RAW / "listings").mkdir(parents=True, exist_ok=True)
    jobs = [(f"{BASE}/listings/metadata/listings_{i:x}.json.gz", RAW / f"listings/listings_{i:x}.json.gz") for i in range(16)]
    jobs.append((f"{BASE}/images/metadata/images.csv.gz", RAW / "images.csv.gz"))
    download(jobs)


def download(jobs: list[tuple[str, Path]]) -> None:
    def one(job: tuple[str, Path]) -> int:
        url, path = job
        if path.exists():
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    body = r.read()
                break
            except OSError:  # 연결이 잠깐 끊기는 일이 잦다. 받은 것은 남아 있어 다시 돌려도 된다
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        part = path.with_suffix(".part")
        part.write_bytes(body)
        part.rename(path)
        return len(body)

    with ThreadPoolExecutor(32) as pool:
        print(f"{len(jobs)}개 확인, {sum(pool.map(one, jobs)) / 1e6:.1f}MB 새로 받음")


def pick() -> None:
    rows: list[dict[str, Any]] = []
    for f in sorted((RAW / "listings").glob("*.gz")):
        with gzip.open(f, "rt") as fh:
            rows += [d for line in fh if (d := json.loads(line))["product_type"][0]["value"] in TYPES and d.get("main_image_id")]
    use: collections.Counter[str] = collections.Counter()
    for d in rows:
        use.update({d["main_image_id"], *(d.get("other_image_id") or [])})
    shared = {i for i, n in use.items() if n > SHARED_LIMIT}

    # 사진을 하나라도 같이 쓰는 등록은 같은 상품으로 본다 (크기·나라만 다른 등록이 많다)
    same = Groups()
    for d in rows:
        d["images"] = [i for i in dict.fromkeys([d["main_image_id"], *(d.get("other_image_id") or [])]) if i not in shared]
        for i in d["images"]:
            same.join("L" + d["item_id"] + d["domain_name"], "I" + i)
    members: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for d in rows:
        if d["images"]:
            members[same.find("I" + d["images"][0])].append(d)

    fam = Groups()
    products = []
    for key, ds in members.items():
        for d in ds:
            for k in family_keys(d):
                fam.join(key, k)
        ds.sort(key=lambda d: (not english(d, "item_name"), d["item_id"], d["domain_name"]))
        head = ds[0]
        images = list(head["images"])  # 묶인 다른 등록의 사진은 색이 다를 수 있어 섞지 않는다
        main = head["main_image_id"] if head["main_image_id"] not in shared else images[0]
        images.remove(main)
        products.append({
            "id": head["item_id"], "key": key, "main": main, "others": images,
            "name": english(head, "item_name"),
            "color": next((c for d in ds if (c := color_of(d))), ""),
            "kind": next((k for d in ds if (k := kind_of(d))), ""),
        })
    for p in products:
        p["family"] = fam.find(p.pop("key"))
    products = [p for p in products if p["others"] and p["name"]]
    products = list({p["id"]: p for p in products}.values())

    rng = random.Random(SEED)
    families = sorted({p["family"] for p in products})
    rng.shuffle(families)
    # 큰 묶음이 목록을 채우지 않게 묶음마다 최대 4개
    chosen, per = [], collections.Counter[str]()
    order = {f: n for n, f in enumerate(families)}
    products.sort(key=lambda p: (order[p["family"]], p["id"]))
    for p in products:
        if per[p["family"]] < 4:
            per[p["family"]] += 1
            rng.shuffle(p["others"])
            p["others"] = p["others"][:OTHERS]
            p["family"] = f"f{order[p['family']]}"
            chosen.append(p)
    print(f"등록 {len(rows)} → 상품 {len(products)} → 묶음 {len(families)}, 고른 후보 {len(chosen)}")
    chosen = chosen[: int((CATALOG + UNKNOWN) * 2 * 1.2)]  # 뒤에서 빠질 몫 20%
    wanted = {i for p in chosen for i in [p["main"], *p["others"]]}
    with gzip.open(RAW / "images.csv.gz", "rt") as fh:
        paths = {r["image_id"]: r["path"] for r in csv.DictReader(fh) if r["image_id"] in wanted}
    (RAW / "candidates.json").write_text(json.dumps({"products": chosen, "paths": paths}, ensure_ascii=False))
    print(f"후보 {len(chosen)}개, 사진 {len(wanted)}장")


def fetch(source: Path) -> None:
    data = json.loads(source.read_text())
    download([(f"{BASE}/images/small/{p}", IMAGES / p) for p in data["paths"].values()])


def dhash(path: Path) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return int("".join("1" if x else "0" for x in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def tiny(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)


def split() -> None:
    data = json.loads((RAW / "candidates.json").read_text())
    paths: dict[str, str] = data["paths"]
    people = set((RAW / "people.txt").read_text().split())
    hashes = {i: dhash(IMAGES / p) for i, p in paths.items()}

    def near(a: str, b: str) -> bool:
        return (hashes[a] ^ hashes[b]).bit_count() <= NEAR

    out: dict[str, dict[str, list[dict[str, Any]]]] = {s: {"catalog": [], "unknown": []} for s in ("dev", "test")}
    mains: list[tuple[int, np.ndarray]] = []
    dropped: collections.Counter[str] = collections.Counter()
    side_of: dict[str, tuple[str, str]] = {}
    full = {("dev", "catalog"): CATALOG, ("test", "catalog"): CATALOG, ("dev", "unknown"): UNKNOWN, ("test", "unknown"): UNKNOWN}
    rng = random.Random(SEED)
    for p in data["products"]:
        good = [i for i in [p["main"], *p["others"]] if i in paths and paths[i] not in people]
        dropped["사람이 보이는 사진"] += len(p["others"]) + 1 - len(good)
        if p["main"] not in good:
            dropped["상품: 대표 사진 못 씀"] += 1
            continue
        views: list[str] = [p["main"]]
        for i in good[1:]:
            if any(near(i, v) for v in views):
                dropped["같은 상품 안의 거의 같은 사진"] += 1
            else:
                views.append(i)
        if len(views) < 2:
            dropped["상품: 다른 각도 사진 없음"] += 1
            continue
        # 흰 바탕의 옆모습 신발은 모양만 보면 다 비슷하다. 색까지 거의 같을 때만 같은 사진으로 본다
        look = tiny(IMAGES / paths[p["main"]])
        if any((hashes[p["main"]] ^ h).bit_count() <= NEAR and float(np.abs(look - t).mean()) <= SAME_PIXELS for h, t in mains):
            dropped["상품: 대표 사진이 다른 상품과 거의 같음"] += 1
            continue
        if p["family"] not in side_of:
            room = [k for k, n in full.items() if len(out[k[0]][k[1]]) < n]
            if not room:
                break
            side_of[p["family"]] = rng.choices(room, [full[k] for k in room])[0]
        s, part = side_of[p["family"]]
        if len(out[s][part]) >= full[(s, part)]:
            continue
        mains.append((hashes[p["main"]], look))
        out[s][part].append({
            "id": p["id"], "family": p["family"], "name": p["name"], "kind": p["kind"], "color": p["color"],
            "main": views[0], "query": views[1], "extra": views[2:4],
        })
    used = {i for s in out.values() for ps in s.values() for p in ps for i in [p["main"], p["query"], *p["extra"]]}
    META.mkdir(parents=True, exist_ok=True)
    doc = {"source": BASE, "license": "CC BY 4.0", "seed": SEED, "dropped": dict(dropped), "splits": out,
           "paths": {i: paths[i] for i in sorted(used)}}
    (META / "products.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print({s: {k: len(v) for k, v in ps.items()} for s, ps in out.items()}, dict(dropped), f"사진 {len(used)}장")


def phone() -> None:
    """목록에 없는 '진짜 휴대폰 사진' 묶음: clothing-dataset (CC0). 사진은 그 자리에서 읽고 번호만 적는다."""
    people = set((RAW / "phone_people.txt").read_text().split())
    with (PHONE_DIR / "images.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] not in ("Skip", "Not sure", "Other") and r["kids"] == "False"
                and f"{r['image']}.jpg" not in people and (PHONE_DIR / "images" / f"{r['image']}.jpg").exists()]
    rng = random.Random(SEED)
    senders = sorted({r["sender_id"] for r in rows})
    rng.shuffle(senders)
    side = {s: ("dev", "test")[n % 2] for n, s in enumerate(senders)}  # 찍은 사람이 양쪽에 겹치지 않게
    rng.shuffle(rows)
    out: dict[str, list[dict[str, str]]] = {"dev": [], "test": []}
    for s in out:
        for shoes in (True, False):
            out[s] += [{"id": r["image"], "label": r["label"]} for r in rows
                       if side[r["sender_id"]] == s and (r["label"] == "Shoes") == shoes][:100]
    doc = {"source": "https://github.com/alexeygrigorev/clothing-dataset", "commit": "7ed86a9cc56763b6acb35e41cb35184e43a5d218",
           "license": "CC0 1.0", "splits": out}
    (META / "phone.json").write_text(json.dumps(doc, indent=1) + "\n")
    print({s: collections.Counter(r["label"] for r in v) for s, v in out.items()})


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("step", choices=["fetch-meta", "pick", "fetch-candidates", "split", "phone", "fetch"])
    step = a.parse_args().step
    if step == "fetch-meta":
        fetch_meta()
    elif step == "pick":
        pick()
    elif step == "fetch-candidates":
        fetch(RAW / "candidates.json")
    elif step == "split":
        split()
    elif step == "phone":
        phone()
    else:
        fetch(META / "products.json")
    sys.exit(0)
