
from functools import cached_property
from typing import ClassVar
from cv2.typing import MatLike

from .loaders import load_resource_image
from .interface_detection import find_interface_by_template
from .interface_detection import find_location_by_template
from .interface_detection import InterfaceNotFound


class DofusInterface:
    TEMPLATE_DIR: ClassVar[str] = "interfaces_template"
    Bbox = tuple[int, int, int | None, int | None]
    TEMPLATE_SNIPPET_BBOX: ClassVar[Bbox | None] = None
    INTERFACE_NAME: ClassVar[str]
    MINIMAL_INTERFACE_SCORE: ClassVar[float]

    def __init__(self, img: MatLike, theme: str, scale: float) -> None:
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("img must be a 3-channel BGR image, "
                            f"got shape {img.shape}")
        if scale <= 0:
            raise ValueError(f"scale should be greater than zero, got {scale}")

        self._img = img
        self._theme = theme
        self._scale = scale

        self.score: float | None = None
        self.interface: MatLike = self._extract_interface()

    def _load_template(self) -> MatLike:
        return load_resource_image(
            f"{self.TEMPLATE_DIR}/{self.INTERFACE_NAME}/{self._theme}.png")

    @cached_property
    def _template(self) -> MatLike:
        return self._load_template()

    def _extract_interface(self) -> MatLike:
        if self.TEMPLATE_SNIPPET_BBOX is None:
            interface, self.score = find_interface_by_template(
                self._img, self._template, self._scale)
        else:
            sx, sy, sw, sh = self.TEMPLATE_SNIPPET_BBOX
            th, tw = self._template.shape[:2]
            sw = tw if sw is None else sw
            sh = th if sh is None else sh
            
            snippet = self._template[sy : sy+sh, sx : sx+sw]
            (mx, my), self.score = find_location_by_template(
                self._img, snippet, self._scale)

            x = round(mx - sx * self._scale)
            y = round(my - sy * self._scale)
            w = round(tw * self._scale)
            h = round(th * self._scale)

            interface = self._img[y : y+h, x : x+w]
        
        if self.score < self.MINIMAL_INTERFACE_SCORE:
            raise InterfaceNotFound(
                f"{self.INTERFACE_NAME} interface not found "
                f"(theme={self._theme}, scale={self._scale}). "
                f"score < {self.MINIMAL_INTERFACE_SCORE} ({self.score:.2f})")
        return interface
