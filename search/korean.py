"""한국어 질문을 영어로 바꾸는 낱말표. 모델이 영어만 알아서 쓴다. 표에 없는 말은 숨기지 않고 돌려준다."""
import re
from dataclasses import dataclass

COLORS: dict[str, tuple[str, ...]] = {
    "black": ("검은색", "검정색", "검은", "검정", "까만색", "까만", "블랙"),
    "white": ("하얀색", "하얀", "흰색", "흰", "화이트"),
    "navy blue": ("남색", "네이비", "곤색"),
    "light blue": ("하늘색",),
    "blue": ("파란색", "파란", "파랑", "블루"),
    "grey": ("회색", "그레이", "쥐색"),
    "red": ("빨간색", "빨간", "빨강", "레드"),
    "burgundy": ("와인색", "자주색", "버건디"),
    "pink": ("분홍색", "분홍", "핑크색", "핑크"),
    "brown": ("갈색", "브라운", "밤색", "고동색"),
    "beige": ("베이지색", "베이지", "살구색"),
    "green": ("초록색", "초록", "녹색", "그린"),
    "khaki": ("카키색", "카키"),
    "yellow": ("노란색", "노란", "노랑", "옐로"),
    "purple": ("보라색", "보라", "퍼플"),
    "orange": ("주황색", "주황", "오렌지색", "오렌지"),
    "gold": ("금색", "골드", "황금색"),
    "silver": ("은색", "실버"),
}
DETAILS: dict[str, tuple[str, ...]] = {
    "leather": ("가죽", "레더"),
    "suede": ("스웨이드", "세무"),
    "canvas": ("캔버스",),
    "men's": ("남자", "남성용", "남성"),
    "women's": ("여자", "여성용", "여성"),
    "kids": ("아동용", "아동", "어린이"),
    "striped": ("줄무늬", "스트라이프"),
    "floral": ("꽃무늬",),
    "large": ("큰", "대형"),
    "small": ("작은", "소형", "미니"),
}
PRODUCTS: dict[str, tuple[str, ...]] = {
    "running shoes": ("러닝화", "런닝화", "조깅화"),
    "sneakers": ("운동화", "스니커즈"),
    "formal shoes": ("정장구두", "구두", "신사화"),
    "oxford shoes": ("옥스퍼드화", "옥스포드화"),
    "loafers": ("로퍼",),
    "ankle boots": ("앵클부츠",),
    "combat boots": ("워커",),
    "rain boots": ("장화", "레인부츠"),
    "boots": ("부츠",),
    "flip flops": ("쪼리", "조리"),
    "sandals": ("샌들",),
    "slippers": ("슬리퍼", "실내화"),
    "high heels": ("하이힐", "힐"),
    "ballet flats": ("플랫슈즈", "단화"),
    "shoes": ("신발",),
    "shoulder bag": ("숄더백",),
    "crossbody bag": ("크로스백",),
    "tote bag": ("토트백", "에코백"),
    "handbag": ("핸드백", "손가방"),
    "clutch bag": ("클러치백", "클러치"),
    "backpack": ("백팩", "배낭", "책가방"),
    "suitcase": ("캐리어", "여행용가방", "여행가방", "트렁크"),
    "wallet": ("지갑",),
    "bag": ("가방",),
}
# 뜻을 바꾸지 않는 말. 버려도 된다
FILLER = ("있을까요", "있어요", "있나요", "있습니까", "있어", "찾고", "찾습니다", "찾아주세요", "찾아요", "찾아줘", "찾아", "보여주세요", "보여줘",
          "추천해주세요", "추천해줘", "추천", "주세요", "뭐", "혹시", "이런", "좀", "색깔", "색상", "색", "으로", "로", "은", "는", "이", "가", "을", "를", "의", "요")

_TABLE: list[tuple[str, str, int]] = sorted(
    ((ko, en, slot) for slot, table in enumerate((COLORS, DETAILS, PRODUCTS)) for en, words in table.items() for ko in words),
    key=lambda row: -len(row[0]))


@dataclass(frozen=True)
class English:
    english: str  # 상품 말을 하나도 모르면 빈 글
    unknown: list[str]


def has_korean(text: str) -> bool:
    return bool(re.search("[가-힣ㄱ-ㅎㅏ-ㅣ]", text))


def to_english(text: str) -> English:
    if not has_korean(text):
        return English(text.strip(), [])
    text = re.sub(r"여행용\s+가방", "여행용가방", text)
    slots: tuple[list[str], list[str], list[str]] = ([], [], [])
    unknown: list[str] = []
    for token in re.findall(r"[가-힣ㄱ-ㅎㅏ-ㅣ]+|[A-Za-z0-9'-]+", text):
        if not has_korean(token):
            slots[1].append(token)
            continue
        rest = token
        while rest:
            word = next((row for row in _TABLE if rest.startswith(row[0])), None)
            if word:
                slots[word[2]].append(word[1])
                rest = rest[len(word[0]):]
            elif filler := next((f for f in sorted(FILLER, key=len, reverse=True) if rest.startswith(f)), None):
                rest = rest[len(filler):]
            else:
                unknown.append(token)
                break
    # 영어 순서로 놓는다: 색, 꾸밈말, 상품. 같은 말은 한 번만
    words = [w for slot in slots for w in dict.fromkeys(slot)]
    return English(" ".join(words) if slots[2] else "", unknown)
