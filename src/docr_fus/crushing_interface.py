

from functools import cached_property
from cv2.typing import MatLike
import cv2 as cv

from .dofus_interface import DofusInterface
from .interface_detection import InterfaceNotFound
from .interface_detection import find_regions_by_color
from .text_detection import read_text


class Crushing(DofusInterface):
    INTERFACE_NAME = "crushing"
    MINIMAL_INTERFACE_SCORE = 0.4

    def __init__(self, img: MatLike, theme: str, scale: float) -> None:
        super().__init__(img, theme, scale)
        self._row_theme_colors = {
            "Standard": "#292c4c",
            "Bonta": "#434a57",
            "Brakmar": "#373535",
            "Tribute": "#373a30",
            "Gold and Steel": "#3b3630",
            "Belladone": "#423d53",
            "Unicorn": "#493f49",
            "Emerald Mine": "#293331",
            "Sufokia": "#434a57",
            "Pandala": "#3b3630",
            "Wabbit": "#373a30"
        }
        if not theme in self._row_theme_colors:
            raise ValueError(f"theme {theme} not found")

    def _extract_item_rows(self) -> list[MatLike]:
        color_range = 5
        contours = find_regions_by_color(
            self.interface, self._row_theme_colors[self._theme], color_range)
        if not contours:
            raise InterfaceNotFound(
                "no item row found "
                f"(theme:{self._theme}, color_range={color_range}, "
                f"scale={self._scale})")
        rows = []
        for c in contours[::-1]:
            x, y, w, h = cv.boundingRect(c)
            rows.append(self.interface[y:y+h, x:x+w])
        return rows

    def _extract_crushed_items(self) -> list[dict[str, int]]:
        crushed_items = []
        for row in self._item_rows:
            h, w, _ = row.shape
            item_name_area = row[0:h, int(w*.07):int(w*.46)]
            item_coeff_area = row[0:h, int(w*.46):int(w*.60)]
            item_name = " ".join(read_text(item_name_area))
            item_coeff = " ".join(read_text(item_coeff_area))
            item_coeff = "".join(c for c in item_coeff if c in "0123456789")
            crushed_items.append({"name":item_name, "coeff": item_coeff})
        return crushed_items

    @cached_property
    def _item_rows(self) -> list[MatLike]:
        return self._extract_item_rows()

    @cached_property
    def items(self) -> list[dict[str, int]]:
        return self._extract_crushed_items()


        