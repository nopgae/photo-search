"""밖에서 온 사진을 열기 전에 확인한다."""
import io
import threading
import warnings

from PIL import Image, ImageOps

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_JPEG_PIXELS = 50_000_000  # 요즘 휴대폰은 2,400만~4,800만 화소다. JPEG은 줄여서 풀 수 있어 더 받는다
MAX_RATIO = 10  # 모델이 짧은 쪽을 224로 맞추므로, 길쭉한 사진은 긴 쪽이 엄청나게 커진다
WORK_SIDE = 1024
MIN_SIDE = 32
FORMATS = ("JPEG", "PNG", "WEBP")
decoding = threading.BoundedSemaphore(2)  # 사진을 펴는 일은 메모리를 많이 써서 한 번에 둘만 한다


class BadInput(ValueError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def open_picture(body: bytes) -> Image.Image:
    if not body:
        raise BadInput(400, "빈 파일이에요.")
    if len(body) > MAX_BYTES:
        raise BadInput(413, "사진이 너무 커요. 8MB까지 받을 수 있어요.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 큰 사진은 아래에서 직접 막는다
            im: Image.Image = Image.open(io.BytesIO(body), formats=FORMATS)  # 확장자가 아니라 내용으로 판단한다
    except Image.DecompressionBombError:
        raise BadInput(413, "사진의 가로세로가 너무 커요.") from None
    except Exception:
        raise BadInput(415, "JPG, PNG, WebP 사진만 받을 수 있어요.") from None
    jpeg = im.format in ("JPEG", "MPO")
    if im.width * im.height > (MAX_JPEG_PIXELS if jpeg else MAX_PIXELS):
        raise BadInput(413, "사진의 가로세로가 너무 커요.")
    if min(im.size) < MIN_SIDE:
        raise BadInput(422, "사진이 너무 작아요. 32픽셀보다 커야 해요.")
    if max(im.size) > MAX_RATIO * min(im.size):
        raise BadInput(422, "사진이 너무 길쭉해요. 상품이 보이게 잘라 주세요.")
    if im.mode.startswith(("I", "F")):
        raise BadInput(415, "16비트 흑백 사진은 읽을 수 없어요. JPG로 바꿔 주세요.")
    try:
        with decoding:
            if jpeg:
                im.draft("RGB", (WORK_SIDE, WORK_SIDE))
            im.load()
            if im.mode in ("LA", "P", "PA"):
                im = im.convert("RGBA")
            im.thumbnail((WORK_SIDE, WORK_SIDE))
            im = ImageOps.exif_transpose(im)
            if im.mode == "RGBA":  # 투명한 곳이 검게 바뀌지 않게 흰 바탕에 올린다
                im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
            return im.convert("RGB")
    except Exception:
        raise BadInput(422, "사진이 깨져서 열 수 없어요.") from None
