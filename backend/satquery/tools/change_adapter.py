"""Registry adapter for the classical change detector (M5.1 tool, wired in M5.2).

It lets the router find change detection the same way it finds models: by
capability ("change_detect") and image modality, from configs/registry.toml.
It runs in-process (backend kind "builtin"); no AI model is involved.
"""

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine

from satquery.registry.card import ModelCard
from satquery.tools.change import ChangeConfig, ChangeResult, detect_changes


class ChangeDetectorAdapter:
    def __init__(self, card: ModelCard, config: ChangeConfig | None = None) -> None:
        self.card = card
        self.config = config or ChangeConfig()

    def load(self) -> None:
        pass  # nothing to load: plain NumPy/rasterio code

    def unload(self) -> None:
        pass

    def run(
        self,
        before: np.ndarray,
        after: np.ndarray,
        transform: Affine | None = None,
        crs: CRS | None = None,
    ) -> ChangeResult:
        return detect_changes(before, after, transform=transform, crs=crs, config=self.config)
