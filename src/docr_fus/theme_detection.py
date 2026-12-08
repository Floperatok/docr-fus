
import cv2 as cv
from cv2.typing import MatLike
import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from .loaders import load_resource_json
from .utils import hex_to_bgr


class ThemeNotFoundError(Exception):
    pass


class Theme(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    name: str
    colors: list[np.ndarray]

    @field_validator("colors", mode="before")
    @classmethod
    def _convert_colors(cls, colors: list[str]) -> list[np.ndarray]:
        return [hex_to_bgr(c) for c in colors]


def load_themes_colors() -> list[Theme]:
    themes_file = "themes_colors.json" 
    raw = load_resource_json(themes_file)
    return [Theme(**item) for item in raw]


def color_presence_rate(
        img: MatLike, 
        color: np.ndarray, 
        color_range: int = 0) -> float:
    lower_color = color - color_range//2
    upper_color = color + color_range//2 + color_range%2

    mask = cv.inRange(img, lower_color, upper_color)
    return cv.countNonZero(mask) / mask.size * 100


def theme_score(img: MatLike, theme: Theme, color_range: int = 3) -> float:
    rates = [color_presence_rate(img, c, color_range) for c in theme.colors]
    return sum(rates) / len(rates)


def find_theme(img: MatLike) -> str:
    themes = load_themes_colors()
    themes_matching_score = [
        {"name": t.name, "score": theme_score(img, t)} for t in themes
    ]
    return sorted(themes_matching_score, 
        key=lambda d: d["score"], reverse=True)[0]["name"]
