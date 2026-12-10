"""Group replay positions into batches with similar total visit weight."""

from collections.abc import Iterable, Iterator
from heapq import heappop, heappush
from math import isfinite
from random import Random


class WeightBalancedBatchSampler:
    """Place each position into the lightest batch with an open slot.

    Every epoch visits each position exactly once. A short final batch is
    sampled uniformly before balancing the full batches.
    """

    def __init__(self, weights: Iterable[float], batch_size: int, rng: Random):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.weights = tuple(weights)
        if any(not isfinite(weight) or weight < 0 for weight in self.weights):
            raise ValueError("sample weights must be finite and nonnegative")
        self.batch_size = batch_size
        self.rng = rng
        self.full_batches, self.remainder = divmod(len(self.weights), batch_size)

    def __len__(self) -> int:
        return self.full_batches + bool(self.remainder)

    def __iter__(self) -> Iterator[list[int]]:
        positions = list(range(len(self.weights)))
        self.rng.shuffle(positions)
        partial = []
        if self.remainder:
            partial = positions[-self.remainder:]
            del positions[-self.remainder:]
        positions.sort(key=self.weights.__getitem__, reverse=True)

        batches = [[] for _ in range(self.full_batches)]
        available = [(0.0, index) for index in range(self.full_batches)]

        for position in positions:
            total, index = heappop(available)
            batch = batches[index]
            batch.append(position)
            if len(batch) < self.batch_size:
                heappush(available, (total + self.weights[position], index))

        self.rng.shuffle(batches)
        yield from batches
        if partial:
            yield partial
