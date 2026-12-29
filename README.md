# 사진으로 상품 찾기

**사진이나 말을 보내면 상품 800개(신발·가방·지갑) 중에서 맞는 것을 찾는 검색입니다.** 확실하지 않으면 맞다고 하지 않고 "혹시 이 상품인가요?"나 "잘 모르겠어요"라고 답합니다. 패션 사진으로 학습된 공개 모델 FashionCLIP을 추가 학습 없이 썼습니다.

![되묻는 화면: 검은 신발 사진을 넣자 "혹시 이 상품인가요?"라고 묻고 비슷한 상품 다섯 개를 보여 준다](docs/maybe-wide.png)

| 다른 각도에서 찍은 사진으로 같은 상품 찾기 | 1등이 정답 | 5등 안에 정답 |
| --- | --- | --- |
| **이 검색** | **68%** | **82%** |
| 색만 비교하면 | 44% | 59% |
| 이 검색, 일부러 망친 사진(기울임·어둡게·흐리게) | 35% | 53% |

- **한계**: 찾는 실력은 쇼핑몰 사진으로만 쟀습니다. 손님이 휴대폰으로 찍은 사진에서 얼마나 맞는지는 모릅니다.
- **상태**: 연습용 시제품입니다. 배포하지 않았고 실제 가게나 손님에게 쓴 적이 없습니다. 내 컴퓨터에서만 돌아갑니다.
- **여는 방법**: 웹 화면, API, AI 도구(MCP). 셋 다 같은 검색을 씁니다.

코드와 문서는 Claude Code와 함께 작성했습니다(커밋의 `Co-Authored-By`).

> **In English:** Find a product (shoes, bags, wallets) from a photo or a short Korean/English phrase, using FashionCLIP with no extra training. On 800 test products the right one ranks first 68% of the time and in the top five 82% (color histogram baseline: 44% / 59%). On artificially degraded photos, first-place accuracy drops to 35%. When unsure, it asks or says it does not know. Search accuracy was measured only on catalog photos, not on real customer photos, and this prototype is not deployed. Built with Claude Code. Code is MIT; the product data and photos are from Amazon Berkeley Objects (CC BY 4.0).

## 실행

[uv](https://docs.astral.sh/uv/)가 필요합니다. macOS(Apple Silicon)에서 확인했습니다. 설치되는 패키지는 약 1GB입니다.

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python -m pytest tests       # 모델과 사진이 없으면 2개는 건너뜀
```

검색을 켜려면 모델과 상품 사진을 받습니다. 저장소에는 둘 다 들어 있지 않습니다.

```bash
# 모델: 약 610MB, 저장소 옆 ../models/fashion-clip에 받는다 (다른 곳에 두면 MODEL_DIR로 알려 준다)
.venv/bin/hf download patrickjohncyh/fashion-clip \
  config.json merges.txt model.safetensors preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json \
  --revision 7e3ba62ce16b379a1ab479346b66f192e76f51b7 --local-dir ../models/fashion-clip

# 상품 사진: 8,107장, 약 51MB, data/images에 받는다
.venv/bin/python scripts/build_data.py fetch

.venv/bin/python -m search.api         # http://127.0.0.1:8790
```

| 받는 것 | 출처 | 크기 | 라이선스 |
| --- | --- | --- | --- |
| 모델 FashionCLIP | [Hugging Face](https://huggingface.co/patrickjohncyh/fashion-clip) | 약 610MB | MIT |
| 상품 사진 | [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 약 51MB | CC BY 4.0 |
| 휴대폰 사진(평가를 다시 할 때만) | [clothing-dataset](https://github.com/alexeygrigorev/clothing-dataset) | 약 320MB | CC0 |

| 할 일 | 명령 (앞에 `.venv/bin/python -m`) |
| --- | --- |
| 화면 확인(크롬 필요) | `tests.browser` |
| 평가 다시 하기 | `eval.run --split test`, `eval.variants`, `eval.load --device mps`, `eval.memory`, `eval.table` |
| 내 물건 사진으로 채점 | `eval.mine` (사진을 두는 법은 [파일](eval/mine.py) 맨 위에) |
| AI 도구(MCP)로 열기 | `search.mcp_server` (도구 이름 `find_product`) |

평가를 다시 할 때만 `git clone https://github.com/alexeygrigorev/clothing-dataset ../clothing-dataset`도 필요합니다(다른 곳이면 `PHONE_DIR`).

## 어떻게 찾나

1. FashionCLIP이 사진과 영어 글을 똑같이 숫자 512개로 바꿉니다. 비슷한 것끼리 숫자도 비슷합니다.
2. 상품 800개의 대표 사진을 미리 바꿔 두고, 질문이 오면 모두와 견줘 점수가 높은 순서로 보여 줍니다.
3. 1등 점수에 1등과 2등의 차이를 더한 값이 0.867 이상이면 "찾았어요", 0.80 이상이면 "혹시 이 상품인가요?", 그보다 낮으면 "잘 모르겠어요"입니다.
4. 모델은 영어만 압니다. 한국어는 [낱말표](search/korean.py)로 바꾸고, 표에 없는 말은 화면에 적습니다.

## 자세한 결과와 한계

시험용 상품 800개, 괄호는 95% 구간. 나눔과 질문은 모델을 돌리기 전에 정했고, "혹시 이 상품인가요?" 기준 0.80을 뺀 설정은 개발용에서만 골랐습니다([계획과 뒤에 바뀐 것](eval/PLAN.md)). 이 저장소는 작업 기록 없이 새로 시작해서, 그 순서를 커밋으로 확인할 수는 없습니다.

<details>
<summary>숫자표 전체</summary>

<!-- 숫자표 시작: python -m eval.table -->
| 사진으로 찾기 (상품 800개) | 1등이 정답 | 5등 안에 정답 |
| --- | --- | --- |
| FashionCLIP | 68.0% (64.6~71.2) | 82.1% (79.4~84.7) |
| 색 분포 | 44.4% (40.5~47.7) | 59.1% (55.4~62.5) |
| FashionCLIP, 망친 사진 | 34.6% (31.4~38.0) | 53.4% (49.9~57.1) |
| 아무거나 고르기 | 0.12% | 0.62% |

| 말로 찾기 (질문 62개) | 1등이 맞음 | 5등 안에 맞는 것 |
| --- | --- | --- |
| 영어 | 72.6% (61.3~83.9) | 91.9% (83.9~98.4) |
| 한국어(낱말표) | 69.4% (58.1~80.6) | 90.3% (82.3~96.8) |
| 한국어 그대로 | 1.6% (0.0~4.8) | 14.5% (6.5~24.2) |
| 아무거나 고르기 | 1.8% | 8.3% |

안 파는 물건을 묻는 한국어 질문 26개 중 막은 비율: 100.0% (87.1~100.0)

| 모르겠음 판단 (사진) | 값 |
| --- | --- |
| 파는 상품에 "찾았어요"라고 답함 | 34.5% (31.1~38.0) |
| 그렇게 답했을 때 맞음 | 94.6% (91.6~97.4) |
| "찾았어요"가 아닐 때 후보 5개 안에 정답이 있음 | 73.5% (69.7~77.3) |
| 목록에 없는 상품에 "찾았어요"라고 하지 않음 | 93.1% (89.8~96.3) |
| 위의 바로잡기 전 값 (250개) | 93.2% (89.9~96.3) |
| 목록에 없는 신발의 휴대폰 사진에 "찾았어요"라고 하지 않음 | 100.0% (96.3~100.0) |
| 망친 사진에 "찾았어요"라고 답함 | 5.4% (3.9~6.9) |
| 전부 섞어서, "찾았어요" 중 맞음 (목표 90%) | 89.1% (85.5~92.6), 293개 중 261개 |
| 없는 상품을 묻는 손님이 10%라면 | 92.5% (89.7~95.2) |
| 없는 상품을 묻는 손님이 절반이라면 | 78.9% (72.6~85.7) |

| "찾았어요" 기준 | 파는 상품에 답함 | 그중 맞음 | 없는 상품에 잘못 답함 |
| --- | --- | --- | --- |
| 0.750 | 73.0% / 69.9% | 80.0% / 80.0% | 47.6% / 43.6% |
| 0.800 | 55.8% / 52.8% | 85.7% / 87.4% | 25.0% / 25.2% |
| 0.820 | 49.6% / 47.1% | 88.7% / 90.5% | 18.5% / 17.2% |
| 0.850 | 40.0% / 36.4% | 92.5% / 95.2% | 12.1% / 8.8% |
| 0.867 (지금) | 34.5% / 32.9% | 94.6% / 96.6% | 6.9% / 7.2% |
| 0.900 | 26.9% / 24.8% | 96.3% / 99.0% | 2.4% / 3.2% |

칸마다 시험용 / 개발용.

| "혹시 이 상품인가요?" (0.80~0.867) | 값 |
| --- | --- |
| 파는 상품을 물었을 때 이 답이 나옴 | 21.2% (18.3~24.1) |
| 그때 1등이 맞음 | 71.2% (64.3~77.8) |
| 없는 상품을 물었을 때 이 답이 나옴 | 18.1% (13.4~22.9) |
| 이 답의 1등이 맞음: 가진 질문을 섞어서 / 없는 상품이 절반이면 | 56.3% (49.5~62.9) / 38.4% (31.6~45.8) |

| 동시 요청 (이 맥 안에서만) | 초당 처리 | 가운데 시간 | 느린 5% | 거절 |
| --- | --- | --- | --- | --- |
| 1 | 60.0 | 16ms | 19ms | 0 |
| 2 | 86.3 | 23ms | 24ms | 0 |
| 4 | 84.2 | 47ms | 52ms | 0 |
| 8 | 82.2 | 95ms | 104ms | 0 |
| 16 | 83.2 | 190ms | 200ms | 0 |
| 32 | 75.9 | 199ms | 278ms | 460 |
<!-- 숫자표 끝 -->

</details>

<details>
<summary>읽는 법, 틀린 이유, 부하와 메모리</summary>

- 질문 사진도 쇼핑몰이 찍은 사진이다. 진짜 손님 사진으로 찾는 실력은 재지 못했다. 일부러 망친 사진에서는 절반쯤으로 떨어진다.
- 휴대폰 사진을 모두 막은 것은 좋은 소식만은 아니다. 파는 상품이라도 사진이 거칠면 거의 다 "찾았어요"가 나오지 않는다.
- 답이 맞는 비율은 손님이 무엇을 묻는지에 달렸다. 없는 상품을 많이 물을수록 떨어진다(표의 10%와 절반).
- **"혹시 이 상품인가요?"의 기준 0.80은 아직 검증하지 않았다.** 시험용 숫자를 본 뒤 정한 값이라 새 자료로 다시 재야 한다.
- 없는 상품 250개 중 2개는 목록 상품과 크기·세트 수만 달라 채점에서 뺐다([이유](data/meta/exclusions.json)).
- 색만 다른 같은 모델 일부가 개발용과 시험용 양쪽에 남았다. 거의 같은 사진이 있는 20개를 빼고 다시 재면 67.8% / 82.0%로 거의 같다(`eval.variants`).
- 말로 찾기는 66개 중 목록에 정답이 없는 4개를 뺀 62개다. 영어는 모르는 상표를 알려 주지 못한다("Nike shoes"에도 다른 신발을 보여 준다).
- 한국어 질문과 낱말표는 같은 AI(Claude)가 썼다. 실제 손님 말로 재면 더 나쁠 수 있다. 낱말표에 없는 말이 나오면 숨기지 않고 화면에 적는다.
- 한국어로 안 파는 물건을 물으면 점수가 아니라 낱말표가 막는다. 표에 없는 물건은 모두 "모르는 말"이 된다.
- 목록에 상품마다 다른 각도 사진을 더 넣었더니 개발용에서 1등 정답이 65.8%에서 42.4%로 떨어졌다. 찍은 각도가 같은 다른 상품을 고르기 때문으로 보인다(각도만 따로 재지는 않았다). 그래서 대표 사진 한 장만 쓴다.

**틀린 질문 40개를 Claude가 눈으로 나눈 것** (`python -m eval.failure_sheet 그림.png`): 바닥만 찍음 11, 뒤나 옆만 11, 위에서 찍음 7, 안쪽 4, 크기표·연출 사진 4, 가까이 찍음 3. 사람이 다시 확인하지 않았다.

**동시 요청**: 모델이 하나라 2명부터는 처리량이 늘지 않고 기다리는 시간만 는다. 16개가 밀리면 그다음은 바로 거절한다(503). 다른 작업이 함께 도는 M1 Pro 맥에서 잰 값이고 실제 손님 요청이 아니다. 메모리는 약 1.5GB(GPU 포함)이고, GPU 없이 CPU로만 돌리면 초당 25개쯤이다([기록](eval/results/load-cpu.json)).

**받는 사진**: 8MB까지. JPG는 5,000만, PNG·WebP는 1,600만 화소까지, 긴 쪽이 짧은 쪽의 10배 이하. 사진은 한 번에 두 장만 편다. 고치기 전에는 33×200000짜리 작은 PNG 한 장이 메모리를 1.45GB에서 3.6GB로 올렸다(검토를 맡긴 AI가 잰 값). 지금은 바로 거절해 늘지 않는다. 받아 주는 가장 큰 PNG를 16명이 함께 보내면 RSS가 586MB에서 946MB까지 올랐다([기록](eval/results/memory.json)).

</details>

## 팀 프로젝트 Clueless와의 관계

같은 모델을 팀 프로젝트 Clueless에서 옷 종류를 나누는 데 썼습니다. 이 저장소는 그 뒤에 따로 만든 것이고, 팀 코드와 팀 사진은 들어 있지 않습니다.

## License

- 코드: MIT ([LICENSE](LICENSE)).
- 상품 정보(`data/meta/products.json`)와 화면 그림(`docs/`) 속 상품 사진은 코드 라이선스에 들지 않습니다. [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 사진과 정보는 Amazon.com, 자료 제작은 Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente(이상 Amazon.com), Jasmine Collins, Shubham Goel, Jitendra Malik(이상 UC Berkeley). **바꾼 점**: 신발·가방·지갑만 골라 개발용과 시험용으로 나눴고, 종류와 색 이름을 규칙으로 정리했고, 화면에서는 사진을 줄여 보여 줍니다.
- 휴대폰 사진 번호(`data/meta/phone.json`): [clothing-dataset](https://github.com/alexeygrigorev/clothing-dataset), CC0. 사진은 들어 있지 않습니다.
- 모델: FashionCLIP, MIT. 모델 파일은 들어 있지 않습니다.
