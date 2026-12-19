"""Validated public settings shared by the GUI, CLI and job workers."""

import json
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class TrainConfig(Schema):
    games: int = Field(1, ge=1, le=10_000_000)
    blocks: int = Field(1, ge=1, le=32)
    channels: int = Field(16, ge=4, le=512, multiple_of=4)
    simulations: int = Field(2, ge=1, le=100_000)
    batch: int = Field(16, ge=1, le=4096)
    capacity: int = Field(2000, ge=16, le=10_000_000)
    workers: int = Field(1, ge=1, le=16)
    threads: int = Field(1, ge=1, le=32)
    device: Literal["cpu", "cuda"] = "cpu"
    seed: int = Field(42, ge=0, le=2**31 - 1)
    cpuct: float = Field(1.5, gt=0, le=100)
    noise: float = Field(0.25, ge=0, le=1)
    alpha: float = Field(0.3, gt=0, le=10)
    warm_plies: int = Field(30, ge=0, le=1000)
    temperature: float = Field(1, ge=0.01, le=10)
    mate_guard: bool = True
    repetition_penalty: float = Field(0, ge=0, le=0.95)
    tactical_fraction: float = Field(0, ge=0, le=0.5)
    partner_factor: int = Field(1, ge=1, le=4)
    auto_tune: bool = False
    max_plies: int = Field(0, ge=0, le=20000)
    optimizer: Literal["AdamW", "SGD"] = "AdamW"
    lr: float = Field(0.001, gt=0, le=1)
    decay: float = Field(0.0001, ge=0, le=1)
    clip: float = Field(1, gt=0, le=100)
    update_every: int = Field(1, ge=1, le=10000)
    updates: int = Field(1, ge=1, le=1000)
    benchmark_every: int = Field(1000, ge=1, le=10_000_000)
    save_every: int = Field(100, ge=1, le=100000)
    supervised_pretraining: Literal[False] = False

    @model_validator(mode="after")
    def check_training(self) -> Self:
        if self.tactical_fraction and not self.mate_guard:
            raise ValueError("Tactical replay requires the mate guard")
        if self.simulations * self.partner_factor > 100_000:
            raise ValueError("Partner search cannot exceed 100,000 simulations")
        return self

    @classmethod
    def saved(cls, payload: str) -> Self:
        """Preserve pre-guard self-play for unedited continuations of older runs."""
        return cls.model_validate({"mate_guard": False, **json.loads(payload)})

    def improved(self) -> Self:
        """Apply the same training recipe to a new or restored network."""
        return type(self).model_validate(
            self.model_dump()
            | dict(
                simulations=64,
                batch=64,
                capacity=100_000,
                lr=0.0005,
                updates=4,
                update_every=1,
                warm_plies=40,
                mate_guard=True,
                repetition_penalty=0.8,
                tactical_fraction=0.25,
                auto_tune=True,
                workers=max(self.workers, 4) if self.device == "cuda" else self.workers,
            )
        )


PROFILES = {
    "smoke": TrainConfig(),
    "starter": TrainConfig(
        blocks=3, channels=64, simulations=32, batch=64, capacity=100_000, games=1000
    ),
    "extended": TrainConfig(
        blocks=6, channels=96, simulations=128, batch=128, capacity=500_000, games=10000
    ),
}
PROFILES["improved"] = PROFILES["starter"].improved()


class Benchmark(Schema):
    mate_guard: bool = True
    games: int = Field(100, ge=2, le=10000, multiple_of=2)
    levels: tuple[int, ...] = ()
    limit: Literal["nodes", "depth", "time"] = "nodes"
    budget: float = Field(10000, gt=0, le=1e9)
    simulations: int = Field(32, ge=1, le=100000)
    seed: int = Field(701, ge=0, le=2**31 - 1)
    champion: bool = True
    random_baseline: bool = False
    adaptive: bool = False
    glicko: bool = False
    k: float = Field(20, gt=0, le=500)

    @model_validator(mode="after")
    def check_options(self) -> Self:
        if self.limit != "time" and not self.budget.is_integer():
            raise ValueError("Nodes and depth require an integer budget")
        if self.limit == "time" and self.budget > 600:
            raise ValueError("Set a time limit of at most 600 seconds")
        if len(set(self.levels)) != len(self.levels) or len(self.levels) > self.games // 2:
            raise ValueError("Provide distinct strengths with at least one pair each")
        return self


class Settings(Schema):
    engine: str = ""
    benchmark: Benchmark = Benchmark()
    theme: Literal["dark", "light"] = "dark"
    log_level: Literal["INFO", "DEBUG", "WARNING"] = "INFO"
    threads: int = Field(1, ge=1, le=32)
