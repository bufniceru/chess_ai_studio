"""Policy/value model, legality-aware loss and shared inference."""

import queue
import threading
import time
from concurrent.futures import Future
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from .domain import PLANES, SIZE

type State = NDArray[np.float32]
type Prediction = tuple[State, float]


class Predictor(Protocol):
    def predict(self, state: State) -> Prediction: ...


class Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(x + self.layers(x))


class Network(nn.Module):
    def __init__(self, channels: int, blocks: int):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(PLANES, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.ReLU(),
            *[Residual(channels) for _ in range(blocks)],
        )
        self.policy = nn.Conv2d(channels, 73, 1)
        self.value = nn.Sequential(
            nn.Conv2d(channels, 4, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        y = self.trunk(x)
        return self.policy(y).permute(0, 2, 3, 1).reshape(-1, SIZE), self.value(y).flatten()


def losses(
    logits: Tensor, values: Tensor, policy: Tensor, targets: Tensor, legal: Tensor
) -> tuple[Tensor, Tensor]:
    if not legal.any(dim=1).all() or policy[~legal].any():
        raise ValueError("A policy target includes an illegal action or has no legal moves")
    logp = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=1).masked_fill(~legal, 0)
    return -(policy * logp).sum(dim=1).mean(), (values - targets).square().mean()


class Inference:
    def __init__(self, model: Network, device: str = "cpu"):
        self.model = model.eval()
        self.device = device

    @torch.inference_mode()
    def batch(self, states: list[State]) -> list[Prediction]:
        logits, values = self.model(torch.from_numpy(np.stack(states)).to(self.device))
        return list(zip(logits.cpu().numpy(), values.cpu().tolist(), strict=True))

    def predict(self, state: State) -> Prediction:
        return self.batch([state])[0]


class Batcher:
    """Combine pending leaves from independent searches without sharing search state."""

    def __init__(self, engine: Inference, workers: int = 16):
        self.engine = engine
        self.active = workers
        self.lock = threading.Lock()
        self.batches = self.positions = 0
        self.requests: queue.Queue[tuple[State, Future[Prediction]] | None] = queue.Queue()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @property
    def mean_batch(self) -> float:
        return self.positions / max(1, self.batches)

    def retire(self, _future: object) -> None:
        with self.lock:
            self.active -= 1

    def predict(self, state: State) -> Prediction:
        future: Future[Prediction] = Future()
        self.requests.put((state, future))
        return future.result()

    def _serve(self) -> None:
        while (item := self.requests.get()) is not None:
            group = [item]
            # One deadline for the whole batch. A blocked game can have only one
            # outstanding leaf, so dispatch immediately once all live games arrive.
            deadline = time.monotonic() + 0.001
            with self.lock:
                target = min(self.active, 16)
            while len(group) < target:
                try:
                    other = self.requests.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if other is None:
                    self.requests.put(None)
                    break
                group.append(other)
            try:
                results = self.engine.batch([s for s, _ in group])
                self.batches += 1
                self.positions += len(group)
                for (_, f), result in zip(group, results, strict=True):
                    f.set_result(result)
            except Exception as exc:
                for _, f in group:
                    f.set_exception(exc)

    def close(self) -> None:
        self.requests.put(None)
        self.thread.join()
