"""Canonical row-major inputs preserve the frozen reconstruction score/rank contract."""
import numpy as np
from .nf_cic2018_denoising import NormalDenoisingModel


class StableNormalDenoisingModel(NormalDenoisingModel):
    def scores(self, x):
        return super().scores(np.ascontiguousarray(x, dtype=np.float32))
