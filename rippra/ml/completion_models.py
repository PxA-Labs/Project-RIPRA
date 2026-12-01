"""Slope-completion architectures and a precision-defined deployment reference."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sequence_models import SlopeCompletionLSTM
from slope_contract import SLOPE_HISTORY

INFERENCE_PRECISION = "float64_core_float32_io_v1"


class SpatialResidualCompletion(nn.Module):
    """Learn normalized corrections to an exact centroid-distance prior.

    Inputs remain [batch, history+current, dx*m|dy*m|mask_x|mask_y].
    Observed current values are preserved. Geometry ranks have stable tie
    breaking and use integers, avoiding cross-runtime distance rounding.
    """
    def __init__(self, centroids, slope_scale, lookback=SLOPE_HISTORY, hidden_dim=256):
        super().__init__()
        positions = np.asarray(centroids, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 2 or not np.isfinite(positions).all():
            raise ValueError("Finite [nspots,2] centroid coordinates are required")
        if not np.isfinite(slope_scale) or slope_scale <= 0:
            raise ValueError("A positive scale fitted on training sequences is required")
        self.nspots = len(positions)
        self.lookback = lookback
        distances = np.square(positions[:, None] - positions[None, :]).sum(-1)
        order = np.argsort(distances, axis=1, kind="stable")
        ranks = np.argsort(order, axis=1)
        self.register_buffer("neighbour_ranks", torch.tensor(ranks, dtype=torch.int64))
        self.register_buffer("slope_scale", torch.tensor(float(slope_scale), dtype=torch.float32))
        features = (lookback + 1) * 4 * self.nspots + 2 * self.nspots
        self.encoder = nn.Sequential(nn.Linear(features, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.correction = nn.Linear(hidden_dim, 2 * self.nspots)
        # The initial predictor is exactly the spatial baseline.
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def spatial_prior(self, x):
        n = self.nspots
        observed = x[:, -1, :2*n].reshape(-1, 2, n)
        valid = x[:, -1, 2*n:].reshape(-1, 2, n) > 0.5
        ranks = self.neighbour_ranks.reshape(1, 1, n, n)
        scores = torch.where(valid.unsqueeze(-2), ranks, n)
        nearest = torch.argmin(scores, dim=-1)
        copied = torch.gather(observed, -1, nearest)
        prior = torch.where(valid.any(dim=-1, keepdim=True), copied, torch.zeros_like(copied))
        return prior.reshape(-1, 2*n)

    def forward(self, x):
        n = self.nspots
        prior = self.spatial_prior(x)
        normalized = torch.cat((x[:, :, :2*n] / self.slope_scale, x[:, :, 2*n:]), dim=-1)
        features = torch.cat((normalized.flatten(1), prior / self.slope_scale), dim=-1)
        completed = prior + self.slope_scale * self.correction(self.encoder(features))
        return torch.where(x[:, -1, 2*n:] > 0.5, x[:, -1, :2*n], completed)


class StableLSTMInference(nn.Module):
    """Unroll the trained LSTM equations in float64 using portable ONNX ops.

    The fused PyTorch/ORT float32 recurrent kernels accumulate differently.
    Explicit gates provide the same mathematical model with a stable reference,
    without depending on a float64 ONNX LSTM kernel being available.
    """
    def __init__(self, model, rows=SLOPE_HISTORY+1):
        super().__init__()
        self.rows = rows
        self.hidden = model.lstm.hidden_size
        self.layers = model.lstm.num_layers
        for layer in range(self.layers):
            for part in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                self.register_buffer(f"{part}_{layer}", getattr(model.lstm, f"{part}_l{layer}").detach().double().clone())
        self.fc = copy.deepcopy(model.fc).double()
        self.nspots = model.nspots

    def forward(self, inputs):
        x = inputs.to(torch.float64)
        hidden = [x.new_zeros((x.shape[0], self.hidden)) for _ in range(self.layers)]
        cells = [x.new_zeros((x.shape[0], self.hidden)) for _ in range(self.layers)]
        for t in range(self.rows):
            current = x[:, t]
            for layer in range(self.layers):
                gates = (F.linear(current, getattr(self, f"weight_ih_{layer}"), getattr(self, f"bias_ih_{layer}"))
                         + F.linear(hidden[layer], getattr(self, f"weight_hh_{layer}"), getattr(self, f"bias_hh_{layer}")))
                i, f, g, o = gates.chunk(4, dim=-1)
                cells[layer] = torch.sigmoid(f) * cells[layer] + torch.sigmoid(i) * torch.tanh(g)
                hidden[layer] = torch.sigmoid(o) * torch.tanh(cells[layer])
                current = hidden[layer]
        return (self.fc(hidden[-1]) + x[:, -1, :2*self.nspots]).to(torch.float32)


class StableSpatialInference(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = copy.deepcopy(model).double()

    def forward(self, x):
        return self.model(x.to(torch.float64)).to(torch.float32)


def load_completion_model(checkpoint):
    architecture = checkpoint.get("architecture", "slope_lstm")
    if architecture == "spatial_residual_mlp":
        model = SpatialResidualCompletion(checkpoint["centroids"], checkpoint["slope_scale"],
                                          checkpoint["lookback"], checkpoint.get("hidden_dim", 256))
    elif architecture == "slope_lstm":
        model = SlopeCompletionLSTM(nspots=checkpoint["nspots"], hidden_dim=128, num_layers=2)
    else:
        raise ValueError(f"Unknown completion architecture: {architecture}")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def deployment_reference(model, rows=SLOPE_HISTORY+1):
    if isinstance(model, SpatialResidualCompletion):
        return StableSpatialInference(model).eval()
    if isinstance(model, SlopeCompletionLSTM):
        return StableLSTMInference(model, rows).eval()
    raise TypeError("Unsupported completion model for precision-defined inference")
