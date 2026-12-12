"""An original session image and its model input."""

import base64
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image

from replux.tools.session import SessionDirectory


ImageType = Literal["image/png", "image/jpeg", "image/webp", "image/gif"]
_IMAGE_TYPES: dict[str, ImageType] = {
    "PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif",
}
_MAX_SIDE = 2048


@dataclass(frozen=True)
class ToolImage:
    path: Path
    media_type: str
    size_bytes: int
    width: int
    height: int
    model_type: ImageType
    model_data: str = field(repr=False)

    @property
    def description(self) -> str:
        return f"{self.media_type} · {self.width}x{self.height} · {self.size_bytes} bytes · {self.path}"

    @classmethod
    def save(cls, data: str, directory: SessionDirectory) -> "ToolImage | None":
        """Return None for invalid image input. Local write errors propagate."""
        try:
            original = base64.b64decode(data, validate=True)
        except ValueError:
            return None
        try:
            with Image.open(BytesIO(original)) as image:
                width, height = image.size
                source_format = image.format
                assert source_format is not None
                media_type = Image.MIME.get(source_format, f"image/{source_format.lower()}")
                model_type = _IMAGE_TYPES.get(source_format)
                if max(image.size) > _MAX_SIDE or model_type is None:
                    image.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    image.convert("RGBA").save(buffer, "PNG")
                    model_type = "image/png"
                    data = base64.b64encode(buffer.getvalue()).decode("ascii")
                else:
                    image.load()
        except (OSError, Image.DecompressionBombError):
            return None
        path = directory.save_result(original, "." + source_format.lower())
        return cls(path, media_type, len(original), width, height, model_type, data)
