
from pytesseract import Output
import pytesseract
import cv2 as cv
from cv2.typing import MatLike
import numpy as np


def find_text_contours(
        img: MatLike, min_size: int = 5, 
        kernel_shape: tuple[int, int] = (13, 5)) -> list[MatLike]:
    if img.ndim > 2:
        raise ValueError("Error: Input image should be in grayscale,"
                        f"image have {img.shape[-1:]} color channel(s)")

    _, binary = cv.threshold(img, 255, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    # inverse binary if text is black on white background 
    if cv.countNonZero(binary) > binary.size / 2:
        binary = cv.bitwise_not(binary)

    kernel = np.ones(list(kernel_shape)[::-1], np.uint8)
    binary = cv.dilate(binary, kernel, iterations=1)
    contours, _ = cv.findContours(
        binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    valid_contours = []
    for c in contours:
        _, _, w, h = cv.boundingRect(c)
        if w >= kernel_shape[0]+min_size and h >= kernel_shape[1]+min_size:
            valid_contours.append(c)
    return valid_contours


def find_text_size(img: MatLike) -> tuple[float, float]:
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 255, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)

    _, _, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)
    w = stats[1:, cv.CC_STAT_WIDTH]
    h = stats[1:, cv.CC_STAT_HEIGHT]
    return (np.median(w), np.median(h))


def preprocess_for_reading(img: MatLike) -> MatLike:
    target_text_size = 30 # as adviced in pytesseract doc
    text_size = find_text_size(img)

    scaling = target_text_size / text_size[1]
    inter = cv.INTER_CUBIC if scaling > 1 else cv.INTER_AREA
    img = cv.resize(img, None, fx=scaling, fy=scaling, interpolation=inter)

    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    img = (255-img)
    return img


def read_text(img: MatLike, language: str = "fra") -> list[str]:
    preprocessed = preprocess_for_reading(img)
    data = pytesseract.image_to_data(
        preprocessed, output_type=Output.DICT, lang=language)
    output_text = [
        text.strip()
        for text, conf in zip(data["text"], data["conf"])
        if text.strip() and float(conf) > 60
    ]
    return output_text
