import hashlib
import shutil
import sys
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "multilingual-e5-small"
SHA256 = {
    "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
MAX_LENGTH = 512
DIMENSIONS = 384
BATCH_SIZE = 16


def verify_file(path, expected):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 не совпадает для {path.name}. Получено {digest}, ожидалось {expected}.")


def prepare_weights():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, remote in (("tokenizer.json", "tokenizer.json"), ("model.onnx", "onnx/model.onnx")):
        path = MODEL_DIR / name
        if path.is_file():
            verify_file(path, SHA256[name])
            continue

        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{remote}"
        print(f"Загружаю {name}…", flush=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                with urlopen(url, timeout=120) as response:
                    shutil.copyfileobj(response, temporary, length=1024 * 1024)
            verify_file(temporary_path, SHA256[name])
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    print("Веса и токенизатор проверены.")


class Encoder:
    def __init__(self):
        if not all((MODEL_DIR / name).is_file() for name in SHA256):
            raise FileNotFoundError(
                "Для загрузки модели запустите "
                ".venv/bin/python encoder.py"
            )
        for name, expected in SHA256.items():
            verify_file(MODEL_DIR / name, expected)

        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODEL_DIR / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts, kind="passage"):
        if kind not in {"passage", "query"}:
            raise ValueError("kind must be 'passage' or 'query'")
        if isinstance(texts, str):
            raise TypeError("Pass a sequence of texts, not a single string")
        texts = [f"{kind}: {text}" for text in texts]
        vectors = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
        for start in range(0, len(texts), BATCH_SIZE):
            batch = self.tokenizer.encode_batch(texts[start : start + BATCH_SIZE])
            attention = np.array([item.attention_mask for item in batch], dtype=np.int64)
            feed = {
                "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
                "attention_mask": attention,
                "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
            }
            hidden = self.session.run(["last_hidden_state"], feed)[0]
            mask = attention[:, :, None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            vectors[start : start + len(batch)] = pooled
        return vectors


if __name__ == "__main__":
    try:
        prepare_weights()
    except (HTTPException, OSError, ValueError) as error:
        sys.exit(f"Не удалось подготовить веса модели. {error}")
