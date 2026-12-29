"""FashionCLIP을 이 컴퓨터의 파일로만 돌린다. 사진과 글을 같은 512칸 숫자로 바꾼다."""
import os
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessorPil, CLIPModel

Vectors = npt.NDArray[np.float32]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[2] / "models/fashion-clip"))


def pick_device() -> str:
    return os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")


class Encoder:
    def __init__(self, device: str | None = None) -> None:
        self.device = device or pick_device()
        self.model = CLIPModel.from_pretrained(MODEL_DIR, local_files_only=True, use_safetensors=True).to(self.device).eval()
        self.images_in = CLIPImageProcessorPil.from_pretrained(MODEL_DIR, local_files_only=True)
        self.words_in = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.lock = threading.Lock()  # 모델은 한 번에 하나씩만 쓴다

    @staticmethod
    def _unit(x: torch.Tensor) -> Vectors:
        return torch.nn.functional.normalize(x, dim=-1).cpu().numpy().astype(np.float32)

    def images(self, batch: Sequence[Image.Image]) -> Vectors:
        pixels = self.images_in(images=[im.convert("RGB") for im in batch], return_tensors="pt")["pixel_values"]
        with self.lock, torch.inference_mode():
            return self._unit(self.model.get_image_features(pixel_values=pixels.to(self.device)).pooler_output)

    def texts(self, batch: Sequence[str]) -> Vectors:
        words = self.words_in(list(batch), return_tensors="pt", padding=True, truncation=True, max_length=77)
        with self.lock, torch.inference_mode():
            return self._unit(self.model.get_text_features(**words.to(self.device)).pooler_output)
