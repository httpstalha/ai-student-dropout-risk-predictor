"""AI student dropout risk predictor.

An early-warning system that estimates a student's dropout probability from
attendance, grades, fee-payment and engagement signals, explains the top
contributing factors, and recommends concrete interventions.
"""

from .predictor import predict_batch, predict_student, risk_band

__version__ = "0.1.0"

__all__ = ["predict_student", "predict_batch", "risk_band", "__version__"]
