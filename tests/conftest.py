from pathlib import Path

import numpy as np
import pytest
import torch

from chess_ai_studio.config import TrainConfig
from chess_ai_studio.persistence import Store
from chess_ai_studio.training import Trainer


@pytest.fixture(autouse=True)
def deterministic() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(101)
    np.random.seed(101)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture
def trained(store: Store) -> str:
    return Trainer(store, TrainConfig()).run()
