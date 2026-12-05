"""Class alignment for the three-class simulation model."""
from dataclasses import dataclass

import numpy as np

from .modeling import ModelBundle


@dataclass
class CourseScenarioBundle(ModelBundle):
    """Expose simulation scores in the platform's ten-class order."""

    def predict_proba(self, frame):
        probabilities = super().predict_proba(frame)
        aligned = np.zeros((len(frame), len(self.classes)), dtype=float)
        aligned[:, self.estimator.classes_] = probabilities
        return aligned
