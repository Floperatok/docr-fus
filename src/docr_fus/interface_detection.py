

import cv2 as cv
from cv2.typing import MatLike
from cv2.typing import Point
import numpy as np

from .utils import hex_to_bgr
from .loaders import load_resource_image


class InterfaceNotFound(Exception):
    pass
class CouldNotDetectInterface(Exception):
    pass
class InterfaceScaleNotSupported(Exception):
    pass


def find_location_by_template(
        img: MatLike, template: MatLike,
        scale: float = 1.0) -> tuple[Point, float]:
    inter = cv.INTER_CUBIC if scale > 1 else cv.INTER_AREA
    template = cv.resize(
        template, None, fx=scale, fy=scale, interpolation=inter)
    if template.shape[0] > img.shape[0] or template.shape[1] > img.shape[1]:
        raise ValueError("template does not fit in image. "
                        f"img.shape: {img.shape}," 
                        f"template.shape: {template.shape}")

    res = cv.matchTemplate(img, template, cv.TM_CCOEFF_NORMED)
    _, score, _, top_left = cv.minMaxLoc(res)
    return top_left, score


def find_interface_scale(
        img: MatLike, theme: str = "Standard",
        area: tuple[int, int, int, int] | None = None) -> tuple[float, float]:
    template_path = f"interfaces_template/scale/{theme}.png"
    template = load_resource_image(template_path)

    if area is None:
        h, w = img.shape[:2]
        img = img[0:50, w-150:w]
    else:
        img = img[area[0]:area[1], area[2]:area[3]]
    
    min_scale = "70%"
    max_scale = "140%"
    scales = [
        # how the scaling factor is computed by the game (giving my 
        #   observations)
        round(1/9 * (i-1), 3)
        for i in range(int(min_scale[:-1])//10, int(max_scale[:-1])//10 + 1)
    ]
    max_score = -1
    for s in scales:
        _, score = find_location_by_template(img, template, s)
        if score > max_score:
            max_score = score
            found_scale = s
    return (found_scale, max_score)


def find_interface_by_template(
        img: MatLike, template: MatLike, 
        scale: float = 1.0) -> tuple[MatLike, float]:
    top_left, score = find_location_by_template(img, template, scale)
    h, w = template.shape[:2] 
    output = img[top_left[1]:top_left[1]+h, top_left[0]:top_left[0]+w]
    return output, score


def find_regions_by_color(
        img: MatLike, color: np.ndarray | str,
        color_range: int = 2, min_area: int = 500,
        noise_cleanup_size: int = 2, 
        holes_cleanup_size: int = 0) -> list[MatLike]:
    if img.ndim == 2:
        raise ValueError("Expected a color image with 3 channels, "
            f"got {img.ndim}")

    if isinstance(color, str):
        color = hex_to_bgr(color)

    lower_color = color - color_range//2
    upper_color = color + color_range//2 + color_range%2
    mask = cv.inRange(img, lower_color, upper_color)

    kernel = np.ones([noise_cleanup_size, noise_cleanup_size], np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    kernel = np.ones([holes_cleanup_size, holes_cleanup_size], np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(
        mask, cv.RETR_EXTERNAL, 
        cv.CHAIN_APPROX_SIMPLE)    

    contours = [c for c in contours if cv.contourArea(c) >= min_area]
    return contours 
