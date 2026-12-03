"""Deterministic eight-example short-update batches from a PEFT/task bucket."""

from __future__ import annotations

import numpy as np

from pcu_select.types import Sample
from pcu_select.utils.seeding import stable_hash


class ConditionFillerSampler:
    """Select seven distinct pool examples under the focal triple's condition.

    All candidates in the shared pool are eligible for each (PEFT, task) bucket.
    The selected fillers are trained with that same PEFT and evaluated on that
    same task sketch. The triple and seed determine the batch independently of
    anchor, horizon, query order, and labeling phase.
    """

    def __init__(self, samples_by_id: dict[str, Sample], count: int = 7):
        if count < 0:
            raise ValueError("filler count must be nonnegative")
        if len(samples_by_id) <= count:
            raise ValueError(f"short-update batches need at least {count + 1} pool examples")
        self.samples = samples_by_id
        self.ids = sorted(samples_by_id)
        self.index = {sid: i for i, sid in enumerate(self.ids)}
        self.count = count

    def sample(self, sample_id: str, peft_id: str, task_id: str, *, seed: int = 0) -> list[Sample]:
        focal = self.index[sample_id]
        batch_seed = int(stable_hash([seed, sample_id, peft_id, task_id]), 16)
        indices = np.random.default_rng(batch_seed).choice(
            len(self.ids) - 1, size=self.count, replace=False)
        indices += indices >= focal
        return [self.samples[self.ids[int(i)]] for i in indices]
