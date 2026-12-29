"""틀린 질문 40개를 무작위로 뽑아 한 장으로 그린다: 질문 | 정답 | 고른 것. 실행: python -m eval.failure_sheet 저장할.png"""
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

from search.engine import CACHE, IMAGES, load_products

data = load_products()
catalog = data["splits"]["test"]["catalog"]
scores = np.load(CACHE / "eval-test-query.npz")["v"] @ np.load(CACHE / "eval-test-main.npz")["v"].T
picked = scores.argmax(1)
wrong = [int(n) for n in np.flatnonzero(picked != np.arange(len(catalog)))]
size, sheet = 110, Image.new("RGB", (5 * 350, 8 * 126), "white")
for k, n in enumerate(random.Random(0).sample(wrong, 40)):
    x, y = k % 5 * 350, k // 5 * 126
    ImageDraw.Draw(sheet).text((x, y), str(k + 1), fill="red")
    for j, photo in enumerate((catalog[n]["query"], catalog[n]["main"], catalog[picked[n]]["main"])):
        with Image.open(IMAGES / data["paths"][photo]) as im:
            small = im.convert("RGB")
            small.thumbnail((size - 4, size - 4))
            sheet.paste(small, (x + 12 + j * size, y + 8))
sheet.save(sys.argv[1])
