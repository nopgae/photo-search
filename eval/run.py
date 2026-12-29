"""평가. --split dev는 설정을 고르고, --split test는 고른 설정으로 한 번 잰다. 결과는 eval/results/에 쓴다."""
import argparse
import collections
import io
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageEnhance, ImageFilter

from search.engine import CACHE, IMAGES, META, ROOT, SETTINGS, Settings, embed_files, load_products, load_settings, product_scores, signal
from search.korean import has_korean, to_english
from search.model import Encoder, Vectors

OUT = Path(__file__).resolve().parent / "results"
PHONE_DIR = Path(os.environ.get("PHONE_DIR", ROOT.parent / "clothing-dataset"))
SIGNALS = ("top1", "margin", "sum")
PREFIXES = ("", "a photo of ")
TARGET = 0.90
MAYBE = 0.80  # 되묻는 기준. 검토자가 시험용 숫자를 본 뒤 제안한 값이라 개발용에서 고른 값이 아니다
LEVELS = (0.75, 0.80, 0.82, 0.85, 0.8673, 0.90)
Bools = npt.NDArray[np.bool_]
Floats = npt.NDArray[np.float32]


def histogram(path: Path) -> Vectors:
    """비교 대상: 흰 바탕을 뺀 HSV 색 분포. 길이를 1로 맞춰 곱하면 0~1 점수가 된다."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("HSV").resize((96, 96))).reshape(-1, 3)
    a = a[~((a[:, 1] < 20) & (a[:, 2] > 235))]
    h = np.histogramdd(a, bins=(12, 4, 4), range=((0, 256),) * 3)[0].flatten() if len(a) else np.ones(192)
    h = np.sqrt(h)
    return (h / np.linalg.norm(h)).astype(np.float32)


def spoil(im: Image.Image, seed: str) -> Image.Image:
    """질문 사진을 휴대폰 사진처럼 망친다: 색 바탕, 기울임, 잘림, 밝기, 흐림, 압축. 진짜 손님 사진은 아니다."""
    rng = random.Random(seed)
    im = im.convert("RGB")
    wall = tuple(rng.randint(120, 230) for _ in range(3))
    im = im.rotate(rng.uniform(-20, 20), Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    a = np.asarray(im, dtype=np.float32) * np.array(wall, dtype=np.float32) / 255  # 흰 곳이 벽 색이 된다
    im = Image.fromarray(a.astype(np.uint8))
    w, h = im.size
    x, y = rng.uniform(0, .12), rng.uniform(0, .12)
    im = im.crop((int(w * x), int(h * y), int(w * (x + .85)), int(h * (y + .85))))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(.6, 1.25)).filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.3)))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=rng.randint(35, 70))
    return Image.open(io.BytesIO(out.getvalue()))


class Data:
    def __init__(self, split: str, encoder: Encoder) -> None:
        data = load_products()
        self.catalog = data["splits"][split]["catalog"]
        self.unknown = data["splits"][split]["unknown"]
        wrong = json.loads((META / "exclusions.json").read_text())["unknown"]
        self.fair = np.array([p["id"] not in wrong for p in self.unknown])  # 채점에 쓰는 '목록에 없는 상품'
        self.phone = json.loads((META / "phone.json").read_text())["splits"][split]
        paths = {i: IMAGES / p for i, p in data["paths"].items()}
        self.path = paths
        groups = {
            "main": [paths[p["main"]] for p in self.catalog],
            "extra": [paths[i] for p in self.catalog for i in p["extra"]],
            "query": [paths[p["query"]] for p in self.catalog],
            "unknown": [paths[p["query"]] for p in self.unknown],
            "phone": [PHONE_DIR / "images" / f"{r['id']}.jpg" for r in self.phone],
        }
        self.extra_owner = [n for n, p in enumerate(self.catalog) for _ in p["extra"]]
        self.v = {name: cached(f"{split}-{name}", files, encoder) for name, files in groups.items()}
        self.files = groups
        self.n = len(self.catalog)
        self.families = np.array([p["family"] for p in self.catalog])

    def scores(self, queries: Vectors, use_extra: bool) -> Floats:
        photos, owner = self.v["main"], list(range(self.n))
        if use_extra:
            photos, owner = np.concatenate([photos, self.v["extra"]]), owner + self.extra_owner
        return product_scores(queries, photos, np.array(owner), self.n)


def cached(name: str, files: list[Path], encoder: Encoder) -> Vectors:
    file, keys = CACHE / f"eval-{name}.npz", [f.stem for f in files]
    if file.exists() and (old := np.load(file))["keys"].tolist() == keys:
        return old["v"]
    v = embed_files(encoder, files)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(file, keys=np.array(keys), v=v)
    return v


def rate(hit: Bools, groups: npt.NDArray[Any] | None = None) -> dict[str, float | int | None]:
    """비율과 95% 구간. 묶음(같은 모델)을 통째로 다시 뽑는다."""
    x = hit.astype(float)
    if not len(x):
        return {"n": 0, "value": None, "low": None, "high": None}
    _, g = np.unique(groups if groups is not None else np.arange(len(x)), return_inverse=True)
    total, count = np.bincount(g, x), np.bincount(g)
    picks = np.random.default_rng(0).integers(0, len(total), (2000, len(total)))
    low, high = np.percentile(total[picks].sum(1) / count[picks].sum(1), [2.5, 97.5])
    if x.min() == x.max():  # 모두 맞거나 모두 틀리면 다시 뽑아도 구간이 안 생긴다. 이때는 윌슨 구간을 쓴다
        edge = 1.96**2 / (len(total) + 1.96**2)
        low, high = (1 - edge, 1.0) if x[0] else (0.0, edge)
    return {"n": len(x), "value": round(float(x.mean()), 6), "low": round(float(low), 6), "high": round(float(high), 6)}


def auroc(score: Floats, good: Bools) -> float:
    a, b = score[good], score[~good]
    return float(((a[:, None] > b).mean() + (a[:, None] == b).mean() / 2))


def recalls(s: Floats, d: Data) -> dict[str, Any]:
    order = np.argsort(-s, axis=1, kind="stable")
    truth = np.arange(d.n)[:, None]
    same_model = d.families[order] == d.families[:, None]
    return {
        "recall@1": rate((order[:, :1] == truth).any(1), d.families),
        "recall@5": rate((order[:, :5] == truth).any(1), d.families),
        "same_model@1": rate(same_model[:, :1].any(1), d.families),
        "same_model@5": rate(same_model[:, :5].any(1), d.families),
    }


def relevance(q: dict[str, Any], d: Data) -> Bools:
    return np.array([p["kind"] in q["kinds"] and q["color"] in ("", p["color"]) for p in d.catalog], dtype=bool)


def text_scores(phrases: list[str], prefix: str, d: Data, use_extra: bool, encoder: Encoder) -> Floats:
    return d.scores(encoder.texts([prefix + p for p in phrases]), use_extra)


def text_hits(s: Floats, relevant: Bools) -> tuple[Bools, Bools]:
    order = np.argsort(-s, axis=1, kind="stable")
    got = np.take_along_axis(relevant, order[:, :5], axis=1)
    return got[:, 0], got.any(1)


def tune(d: Data, queries: list[dict[str, Any]], encoder: Encoder) -> tuple[Settings, dict[str, Any]]:
    log: dict[str, Any] = {}
    truth = np.arange(d.n)
    by_index = {extra: float((d.scores(d.v["query"], extra).argmax(1) == truth).mean()) for extra in (False, True)}
    use_extra = by_index[True] > by_index[False]
    log["목록 사진 수별 recall@1"] = {"대표만": by_index[False], "다른 사진도": by_index[True]}

    s = np.concatenate([d.scores(d.v[g], use_extra) for g in ("query", "unknown", "phone")])
    right = np.concatenate([s[: d.n].argmax(1) == truth, np.zeros(len(s) - d.n, dtype=bool)])
    areas = {how: auroc(signal(s, how), right) for how in SIGNALS}
    how = max(areas, key=lambda k: areas[k])
    log["확신 신호별 AUROC"] = areas
    x = signal(s, how)
    order = np.argsort(-x)
    precision = np.cumsum(right[order]) / np.arange(1, len(x) + 1)
    enough = np.flatnonzero(precision >= TARGET)
    if not len(enough):
        raise SystemExit("90%를 만족하는 기준값이 없음")
    image_threshold = float(x[order][enough[-1]])

    sold = [q for q in queries if q["kinds"]]
    not_sold = [q for q in queries if not q["kinds"]]
    relevant = np.array([relevance(q, d) for q in sold])
    keep = relevant.any(1)
    tries = {}
    for prefix in PREFIXES:
        h1, h5 = text_hits(text_scores([q["en"] for q in sold], prefix, d, use_extra, encoder)[keep], relevant[keep])
        tries[prefix] = (float(h1.mean()), float(h5.mean()))
    prefix = max(PREFIXES, key=lambda p: tries[p])
    log["글 앞말별 hit@1, hit@5"] = tries
    a = text_scores([q["en"] for q in sold], prefix, d, use_extra, encoder).max(1)
    b = text_scores([q["en"] for q in not_sold], prefix, d, use_extra, encoder).max(1)
    cuts = np.unique(np.concatenate([a, b]))
    middles = (cuts[1:] + cuts[:-1]) / 2
    balance = [((a >= t).mean() + (b < t).mean()) / 2 for t in middles]
    best = int(np.argmax(balance))
    log["글 기준값의 균형 정확도"] = float(balance[best])
    return Settings(use_extra=use_extra, image_signal=how, image_threshold=round(image_threshold, 4),
                    image_maybe=MAYBE,
                    text_prefix=prefix, text_threshold=round(float(middles[best]), 4)), log


def mixed(known: Bools, right: Bools, unknown: Bools, d: Data, share: float | None) -> dict[str, float]:
    """답한 것 중 맞은 비율. share는 목록에 없는 상품을 묻는 비율이고, None이면 가진 질문을 그대로 섞는다."""
    families = np.concatenate([d.families, np.array([p["family"] for p, ok in zip(d.unknown, d.fair, strict=True) if ok])])
    weight = np.ones(len(families))
    if share is not None:
        weight[: d.n], weight[d.n :] = (1 - share) / d.n, share / len(unknown)
    said = np.concatenate([known, unknown]) * weight
    good = np.concatenate([known & right, np.zeros(len(unknown), dtype=bool)]) * weight
    _, g = np.unique(families, return_inverse=True)
    a, b = np.bincount(g, good), np.bincount(g, said)
    picks = np.random.default_rng(0).integers(0, len(a), (2000, len(a)))
    low, high = np.percentile(a[picks].sum(1) / b[picks].sum(1), [2.5, 97.5])
    return {"value": round(float(a.sum() / b.sum()), 6), "low": round(float(low), 6), "high": round(float(high), 6)}


def levels(d: Data, cfg: Settings) -> dict[str, Any]:
    """기준값을 바꾸면 무엇을 얻고 잃는지, 그리고 되묻는 구간의 1등이 얼마나 맞는지."""
    s = d.scores(d.v["query"], cfg["use_extra"])
    x, right = signal(s, cfg["image_signal"]), s.argmax(1) == np.arange(d.n)
    no = signal(d.scores(d.v["unknown"], cfg["use_extra"]), cfg["image_signal"])[d.fair]
    families = np.array([p["family"] for p in d.unknown])[d.fair]
    maybe, no_maybe = (x >= cfg["image_maybe"]) & (x < cfg["image_threshold"]), (no >= cfg["image_maybe"]) & (no < cfg["image_threshold"])
    return {
        "기준별": [{"기준": t, "파는 상품에 답함": round(float((x >= t).mean()), 6), "그중 맞음": round(float(right[x >= t].mean()), 6),
                  "목록에 없는 상품에 잘못 답함": round(float((no >= t).mean()), 6)} for t in LEVELS],
        "되묻는 구간": {
            "파는 상품이 들어온 비율": rate(maybe, d.families), "파는 상품이면 1등이 맞음": rate(right[maybe], d.families[maybe]),
            "목록에 없는 상품이 들어온 비율": rate(no_maybe, families),
            "둘을 섞으면 1등이 맞음": mixed(maybe, right, no_maybe, d, None), "절반이 목록에 없는 상품이면 1등이 맞음": mixed(maybe, right, no_maybe, d, 0.5),
        },
    }


def decisions(d: Data, cfg: Settings, query: Vectors) -> dict[str, Any]:
    s = d.scores(query, cfg["use_extra"])
    answered = signal(s, cfg["image_signal"]) >= cfg["image_threshold"]
    right = s.argmax(1) == np.arange(d.n)
    top5 = (np.argsort(-s, axis=1, kind="stable")[:, :5] == np.arange(d.n)[:, None]).any(1)
    out: dict[str, Any] = {
        "파는 상품: 답하지 않았을 때 5등 안에 정답": rate(top5[~answered], d.families[~answered]),
        "파는 상품: 답한 비율": rate(answered, d.families),
        "파는 상품: 답한 것 중 맞은 비율": rate(right[answered], d.families[answered]),
        "파는 상품: 1등이 맞았는데 모르겠다고 한 비율": rate(~answered[right], d.families[right]),
        "파는 상품: 1등이 틀렸을 때 막은 비율": rate(~answered[~right], d.families[~right]),
    }
    wrong = int((answered & ~right).sum())
    ok = int((answered & right).sum())
    shoes = np.array([r["label"] == "Shoes" for r in d.phone])
    un = np.array([p["family"] for p in d.unknown])
    for name, v, g in (("목록에 없는 상품", d.v["unknown"][d.fair], un[d.fair]), ("휴대폰 사진: 목록에 없는 신발", d.v["phone"][shoes], None),
                       ("휴대폰 사진: 옷", d.v["phone"][~shoes], None)):
        no = signal(d.scores(v, cfg["use_extra"]), cfg["image_signal"]) < cfg["image_threshold"]
        out[f"{name}: 막은 비율"] = rate(no, g)
        wrong += int((~no).sum())
    all_no = signal(d.scores(d.v["unknown"], cfg["use_extra"]), cfg["image_signal"]) < cfg["image_threshold"]
    out["목록에 없는 상품: 막은 비율(바로잡기 전)"] = rate(all_no, un)
    out["전체 섞음: 답한 것 중 맞은 비율"] = {"답함": ok + wrong, "맞음": ok} | mixed(answered, right, ~all_no[d.fair], d, None)
    out["없는 상품을 묻는 비율별: 답한 것 중 맞은 비율"] = {f"{p:.0%}": mixed(answered, right, ~all_no[d.fair], d, p) for p in (0.1, 0.5)}
    return out


def text_report(d: Data, cfg: Settings, queries: list[dict[str, Any]], encoder: Encoder) -> dict[str, Any]:
    use, limit = cfg["use_extra"], cfg["text_threshold"]
    sold = [q for q in queries if q["kinds"]]
    relevant = np.array([relevance(q, d) for q in sold])
    keep = relevant.any(1)
    sold, relevant = [q for q, k in zip(sold, keep, strict=True) if k], relevant[keep]
    no = [q for q in queries if not q["kinds"]]
    out: dict[str, Any] = {"목록에 정답이 없어 뺀 질문": int((~keep).sum()),
                           "아무거나 골랐을 때 hit@1": round(float(relevant.mean()), 4),
                           "아무거나 골랐을 때 hit@5": round(float((1 - (1 - relevant.mean(1)) ** 5).mean()), 4)}
    mapped, mapped_no = [to_english(q["ko"]) for q in sold], [to_english(q["ko"]) for q in no]
    ways = {
        "영어": ([q["en"] for q in sold], [q["en"] for q in no], [False] * len(sold), [False] * len(no)),
        "한국어(낱말표)": ([m.english for m in mapped], [m.english for m in mapped_no], [bool(m.unknown) for m in mapped], [bool(m.unknown) for m in mapped_no]),
        "한국어 그대로": ([q["ko"] for q in sold], [q["ko"] for q in no], [False] * len(sold), [False] * len(no)),
    }
    first: dict[str, Bools] = {}
    for name, (a, b, unk_a, unk_b) in ways.items():
        s = text_scores(a, cfg["text_prefix"], d, use, encoder)
        s[[not x for x in a]] = -1  # 아는 말이 하나도 없으면 결과를 내지 않는다
        h1, h5 = text_hits(s, relevant)
        empty = np.array([not x for x in a])
        h1, h5 = h1 & ~empty, h5 & ~empty
        first[name] = h5
        answered = (s.max(1) >= limit) & ~np.array(unk_a)
        s_no = text_scores(b, cfg["text_prefix"], d, use, encoder)
        blocked = (s_no.max(1) < limit) | np.array(unk_b) | np.array([not x for x in b])
        out[name] = {"hit@1": rate(h1), "hit@5": rate(h5), "파는 물건: 답한 비율": rate(answered),
                     "답한 것 중 1등이 맞은 비율": rate(h1[answered]), "안 파는 물건: 막은 비율": rate(blocked),
                     "안 파는 물건: 점수만으로 막은 비율": rate((s_no.max(1) < limit) & np.array([bool(x) for x in b]))}
        if name != "한국어 그대로":
            out[name]["1등이 틀린 질문"] = [q["ko"] if name != "영어" else q["en"] for q, h in zip(sold, h1, strict=True) if not h]
    diff = first["한국어(낱말표)"].astype(float) - first["영어"].astype(float)
    boot = diff[np.random.default_rng(0).integers(0, len(diff), (2000, len(diff)))].mean(1)
    out["한국어 손해(hit@5, 낱말표 - 영어)"] = {"value": round(float(diff.mean()), 4), "low": round(float(np.percentile(boot, 2.5)), 4), "high": round(float(np.percentile(boot, 97.5)), 4)}
    out["낱말표가 다 알아들은 질문"] = rate(np.array([not m.unknown for m in mapped]))
    out["모르는 말이 남은 질문"] = {q["ko"]: m.unknown for q, m in zip(sold, mapped, strict=True) if m.unknown}
    # 사람이 쓴 영어 상품 이름으로 그 상품 찾기. 이름에는 사진에 안 보이는 말(크기·브랜드)도 있다
    s = text_scores([p["name"] for p in d.catalog], cfg["text_prefix"], d, use, encoder)
    out["ABO 영어 상품 이름 → 그 상품"] = recalls(s, d)
    return out


def failures(d: Data, cfg: Settings) -> dict[str, Any]:
    s = d.scores(d.v["query"], cfg["use_extra"])
    order = np.argsort(-s, axis=1, kind="stable")
    sure = signal(s, cfg["image_signal"]) >= cfg["image_threshold"]
    types: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for n, p in enumerate(d.catalog):
        g = d.catalog[order[n, 0]]
        if g is p:
            continue
        if g["family"] == p["family"]:
            t = "같은 모델의 다른 색·변형"
        elif not (g["kind"] and p["kind"] and g["color"] and p["color"]):
            t = "정보가 비어 나눌 수 없음"
        elif g["kind"] != p["kind"]:
            t = "종류가 다름"
        elif g["color"] != p["color"]:
            t = "종류는 같고 색이 다름"
        else:
            t = "종류·색이 같은 다른 상품"
        types[t].append({"정답": p["id"], "고른 것": g["id"], "질문 사진": p["query"], "정답 순위": int(np.flatnonzero(order[n] == n)[0]) + 1, "확실하다고 했나": bool(sure[n])})
    kinds = collections.defaultdict(list)
    for n, p in enumerate(d.catalog):
        kinds[p["kind"] or "종류 모름"].append(order[n, 0] == n)
    return {"개수": {t: len(v) for t, v in types.items()}, "예": {t: v[:5] for t, v in types.items()},
            "종류별 recall@1": {k: {"n": len(v), "value": round(float(np.mean(v)), 3)} for k, v in sorted(kinds.items())}}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--split", choices=["dev", "test"], required=True)
    split = a.parse_args().split
    encoder = Encoder()
    d = Data(split, encoder)
    queries = [q for q in json.loads((META / "text_queries.json").read_text()) if q["split"] == split]
    assert all(has_korean(q["ko"]) and not has_korean(q["en"]) for q in queries)
    report: dict[str, Any] = {"split": split}
    if split == "dev":
        cfg, report["고르기"] = tune(d, queries, encoder)
        SETTINGS.write_text(json.dumps(cfg, indent=1) + "\n")
    cfg = load_settings()
    report["설정"] = cfg
    report["크기"] = {"파는 상품": d.n, "목록에 없는 상품": len(d.unknown), "휴대폰 사진": len(d.phone), "목록 사진": d.n + (len(d.extra_owner) if cfg["use_extra"] else 0)}

    hist = {g: np.stack([histogram(f) for f in d.files[g]]) for g in ("main", "extra", "query")}
    photos, owner = hist["main"], list(range(d.n))
    if cfg["use_extra"]:
        photos, owner = np.concatenate([photos, hist["extra"]]), owner + d.extra_owner
    spoiled = [spoil(Image.open(f), f.stem) for f in d.files["query"]]
    bad = np.concatenate([encoder.images(spoiled[i : i + 16]) for i in range(0, len(spoiled), 16)])
    report["사진 → 상품"] = {
        "FashionCLIP": recalls(d.scores(d.v["query"], cfg["use_extra"]), d),
        "색 분포": recalls(product_scores(hist["query"], photos, np.array(owner), d.n), d),
        "아무거나": {"recall@1": 1 / d.n, "recall@5": 5 / d.n},
        "FashionCLIP, 대표 사진만": recalls(d.scores(d.v["query"], False), d),
        "FashionCLIP, 망친 사진": recalls(d.scores(bad, cfg["use_extra"]), d),
    }
    report["모르겠음"] = decisions(d, cfg, d.v["query"])
    report["기준값"] = levels(d, cfg)
    report["모르겠음, 망친 사진"] = {k: v for k, v in decisions(d, cfg, bad).items() if k.startswith("파는")}
    report["글 → 상품"] = text_report(d, cfg, queries, encoder)
    report["실패"] = failures(d, cfg)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    print(OUT / f"{split}.json")


if __name__ == "__main__":
    main()
