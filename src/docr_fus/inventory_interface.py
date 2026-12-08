
from .dofus_interface import DofusInterface


class Inventory(DofusInterface):
    INTERFACE_NAME = "inventory"
    MINIMAL_INTERFACE_SCORE = 0.7
    TEMPLATE_SNIPPET_BBOX = (0, 0, None, 37)
