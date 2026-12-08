
import argparse
from functools import cached_property
from cv2.typing import MatLike
import sys
import logging

from .utils import take_screenshot
from .theme_detection import find_theme
from .loaders import load_image
from .interface_detection import find_interface_scale
from .interface_detection import InterfaceNotFound

from .crushing_interface import Crushing
from .inventory_interface import Inventory


class CliError(Exception):
    """ Expected errors """


class Client:
    MINIMUM_SCALE_DETECTION_SCORE = 0.6
    MINIMUM_SCALE_SUPPORTED = 0.889

    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self._img = self._load_img()
        self._theme = find_theme(self._img)
        self._scale = self._interface_scaling()

    def _load_img(self) -> MatLike:
        if self._args.filepath:
            try:
                img = load_image(self._args.filepath)
                return img
            except FileNotFoundError:
                raise CliError(
                    f"file not found: {self._args.filepath}") from None
        return take_screenshot()

    def _interface_scaling(self) -> float:
        scale, score = find_interface_scale(self._img, self._theme)
        if score < self.MINIMUM_SCALE_DETECTION_SCORE:
            raise CliError(
                "could not determine interface size "
                f"score < {self.MINIMUM_SCALE_DETECTION_SCORE} "
                f"({score:.2f})")
        if scale < self.MINIMUM_SCALE_SUPPORTED:
            raise CliError(
                "interface scaling isn't supported "
                f"scale < {self.MINIMUM_SCALE_SUPPORTED}"
                f"({scale})")
        return scale

    @cached_property
    def crushing(self) -> Crushing | None:
        try:
            return Crushing(self._img, self._theme, self._scale)
        except InterfaceNotFound:
            return None

    @cached_property
    def inventory(self) -> Inventory | None:
        try:
            return Inventory(self._img, self._theme, self._scale)
        except InterfaceNotFound:
            return None

    def start(self) -> None:
        if self._args.all or self._args.crushing:
            if self.crushing is None:
                raise CliError("no crushed interface found")
            
            try:
                for item in self.crushing.items:
                    print(f"{item["name"]}, {item["coeff"]}%")
            except InterfaceNotFound:
                raise CliError(f"no crushed items found.") from None
        
        if self._args.all or self._args.inventory:
            if self.inventory is None:
                raise CliError("no inventory interface found")
            # to be continued
            pass


def setup_logging(verbose: bool, debug: bool) -> None:
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        level = logging.WARN
    logging.basicConfig(
        level = level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="docr-fus",
        description="Automatically retrieve interface informations "
                    "using OCR from screenshots")
    parser.add_argument("filepath", nargs="?")
    parser.add_argument("-o", "--output")
    parser.add_argument("--crushing", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()

import time

def main() -> int:
    args = parse_args()
    setup_logging(args.verbose, args.debug)

    try:
        Client(args).start()
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception:
        if args.debug:
            raise
        print("unexpected error (use --debug for details)", file=sys.stderr)
        return 1
    
    return 0


if __name__ == "__main__":
    code = main()
    sys.exit(code)
