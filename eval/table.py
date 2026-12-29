"""README의 숫자표를 결과 파일에서 다시 만든다. 실행: python -m eval.table"""
import json
from typing import Any

from search.engine import ROOT

START, END = "<!-- 숫자표 시작: python -m eval.table -->", "<!-- 숫자표 끝 -->"


def load(name: str) -> dict[str, Any]:
    return json.loads((ROOT / f"eval/results/{name}.json").read_text())


def pct(r: dict[str, Any]) -> str:
    return f"{r['value'] * 100:.1f}% ({r['low'] * 100:.1f}~{r['high'] * 100:.1f})"


def table() -> str:
    t = load("test")
    photo, unsure, text = t["사진 → 상품"], t["모르겠음"], t["글 → 상품"]
    shares = unsure["없는 상품을 묻는 비율별: 답한 것 중 맞은 비율"]
    mixed = unsure["전체 섞음: 답한 것 중 맞은 비율"]
    rows = ["| 사진으로 찾기 (상품 800개) | 1등이 정답 | 5등 안에 정답 |", "| --- | --- | --- |"]
    for name in ("FashionCLIP", "색 분포", "FashionCLIP, 망친 사진"):
        rows.append(f"| {name} | {pct(photo[name]['recall@1'])} | {pct(photo[name]['recall@5'])} |")
    rows += [f"| 아무거나 고르기 | {photo['아무거나']['recall@1']:.2%} | {photo['아무거나']['recall@5']:.2%} |", "",
             f"| 말로 찾기 (질문 {text['영어']['hit@1']['n']}개) | 1등이 맞음 | 5등 안에 맞는 것 |", "| --- | --- | --- |"]
    for name in ("영어", "한국어(낱말표)", "한국어 그대로"):
        rows.append(f"| {name} | {pct(text[name]['hit@1'])} | {pct(text[name]['hit@5'])} |")
    blocked = text["한국어(낱말표)"]["안 파는 물건: 막은 비율"]
    rows += [f"| 아무거나 고르기 | {text['아무거나 골랐을 때 hit@1']:.1%} | {text['아무거나 골랐을 때 hit@5']:.1%} |", "",
             f"안 파는 물건을 묻는 한국어 질문 {blocked['n']}개 중 막은 비율: {pct(blocked)}", "",
             "| 모르겠음 판단 (사진) | 값 |", "| --- | --- |"]
    for label, key in (("파는 상품에 \"찾았어요\"라고 답함", "파는 상품: 답한 비율"), ("그렇게 답했을 때 맞음", "파는 상품: 답한 것 중 맞은 비율"),
                       ("\"찾았어요\"가 아닐 때 후보 5개 안에 정답이 있음", "파는 상품: 답하지 않았을 때 5등 안에 정답"),
                       ("목록에 없는 상품에 \"찾았어요\"라고 하지 않음", "목록에 없는 상품: 막은 비율"),
                       ("위의 바로잡기 전 값 (250개)", "목록에 없는 상품: 막은 비율(바로잡기 전)"),
                       ("목록에 없는 신발의 휴대폰 사진에 \"찾았어요\"라고 하지 않음", "휴대폰 사진: 목록에 없는 신발: 막은 비율")):
        rows.append(f"| {label} | {pct(unsure[key])} |")
    spoiled = t["모르겠음, 망친 사진"]["파는 상품: 답한 비율"]
    rows += [f"| 망친 사진에 \"찾았어요\"라고 답함 | {pct(spoiled)} |",
             f"| 전부 섞어서, \"찾았어요\" 중 맞음 (목표 90%) | {pct(mixed)}, {mixed['답함']}개 중 {mixed['맞음']}개 |",
             f"| 없는 상품을 묻는 손님이 10%라면 | {pct(shares['10%'])} |", f"| 없는 상품을 묻는 손님이 절반이라면 | {pct(shares['50%'])} |", "",
             "| \"찾았어요\" 기준 | 파는 상품에 답함 | 그중 맞음 | 없는 상품에 잘못 답함 |", "| --- | --- | --- | --- |"]
    for a, b in zip(load("dev")["기준값"]["기준별"], t["기준값"]["기준별"], strict=True):
        now = " (지금)" if b["기준"] == t["설정"]["image_threshold"] else ""
        cells = [f"{b[k]:.1%} / {a[k]:.1%}" for k in ("파는 상품에 답함", "그중 맞음", "목록에 없는 상품에 잘못 답함")]
        rows.append(f"| {b['기준']:.3f}{now} | " + " | ".join(cells) + " |")
    ask = t["기준값"]["되묻는 구간"]
    rows += ["", "칸마다 시험용 / 개발용.", "",
             "| \"혹시 이 상품인가요?\" (0.80~0.867) | 값 |", "| --- | --- |",
             f"| 파는 상품을 물었을 때 이 답이 나옴 | {pct(ask['파는 상품이 들어온 비율'])} |",
             f"| 그때 1등이 맞음 | {pct(ask['파는 상품이면 1등이 맞음'])} |",
             f"| 없는 상품을 물었을 때 이 답이 나옴 | {pct(ask['목록에 없는 상품이 들어온 비율'])} |",
             f"| 이 답의 1등이 맞음: 가진 질문을 섞어서 / 없는 상품이 절반이면 | {pct(ask['둘을 섞으면 1등이 맞음'])} / {pct(ask['절반이 목록에 없는 상품이면 1등이 맞음'])} |", "",
             "| 동시 요청 (이 맥 안에서만) | 초당 처리 | 가운데 시간 | 느린 5% | 거절 |", "| --- | --- | --- | --- | --- |"]
    for r in load("load-mps")["결과"]:
        rows.append(f"| {r['동시 요청']} | {r['초당 성공']} | {r['p50 ms']}ms | {r['p95 ms']}ms | {r['거절(503)']} |")
    return "\n".join(rows)


if __name__ == "__main__":
    file = ROOT / "README.md"
    before, rest = file.read_text().split(START)
    file.write_text(f"{before}{START}\n{table()}\n{END}{rest.split(END)[1]}")
