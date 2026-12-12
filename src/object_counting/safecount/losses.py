from torch import Tensor
from torch.nn import functional as F


def density_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Weighted mean squared density error from the FSC-147 configuration."""
    return 250 * F.mse_loss(prediction, target)
