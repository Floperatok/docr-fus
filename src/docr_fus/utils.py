
import cv2 as cv
from cv2.typing import MatLike
import numpy as np
from PIL import ImageGrab


def take_screenshot(bbox: tuple[int, int, int, int] | None = None) -> MatLike:
    img = np.array(ImageGrab.grab(bbox))
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)


def hex_to_bgr(color: str) -> np.ndarray:
    return np.array([
        int(color[i:i+2], 16) for i in (5, 3, 1)], 
        dtype=np.uint8)
