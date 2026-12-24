"""Registry adapter for the optical + radar comparison (M7.1 tool, wired in M7.2). No AI model."""

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine

from satquery.registry.card import ModelCard
from satquery.tools.optical_sar import OpticalSarConfig, OpticalSarResult, compare_optical_sar


class OpticalSarAdapter:
    def __init__(self, card: ModelCard, config: OpticalSarConfig | None = None) -> None:
        self.card = card
        self.config = config or OpticalSarConfig()

    def load(self) -> None:
        pass  # nothing to load: plain NumPy/rasterio code

    def unload(self) -> None:
        pass

    def run(
        self,
        green: np.ndarray,
        red: np.ndarray,
        nir: np.ndarray,
        vv: np.ndarray,
        vh: np.ndarray | None = None,
        transform: Affine | None = None,
        crs: CRS | None = None,
    ) -> OpticalSarResult:
        return compare_optical_sar(
            green, red, nir, vv, vh, transform=transform, crs=crs, config=self.config
        )
