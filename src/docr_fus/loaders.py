
from importlib.resources import files
from pathlib import Path

import json
from typing import Any
import cv2 as cv
from cv2.typing import MatLike


def load_resource_json(filepath: str) -> Any:
    """
        loads and returns json from resources folder
    """
    resource = files(__package__) / "resources" / filepath
    if not resource.is_file():
        raise FileNotFoundError(f"Resource not found: {filepath}")
    return json.loads(resource.read_text(encoding="utf-8"))


def load_image(filepath: str | Path, flags: int = cv.IMREAD_COLOR) -> MatLike:
    """
        loads and returns image as opencv matrice
    """
    filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")
    img = cv.imread(filepath, flags)
    if img is None:
        raise ValueError(f"Could not decode image: {filepath}")
    return img


def load_resource_image(
        filepath: str | Path, 
        flags: int = cv.IMREAD_COLOR) -> MatLike:
    """
        loads and returns image from resources folder as opencv matrice
    """
    filepath = Path(filepath)
    resource = files(__package__) / "resources" / filepath.as_posix()
    if not resource.is_file():
        raise FileNotFoundError(f"Resource not found: {filepath}")
    img = cv.imread(str(resource), flags)
    if img is None:
        raise ValueError(f"Could not decode image: {str(resource)}")
    return img
