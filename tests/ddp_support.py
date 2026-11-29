"""Planted helper ranks for ``tests/test_learner_gpus.py``.

Here rather than in the test module because a helper rank is a spawned process that unpickles
its recipe by module name, and a test module is not something it should import.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from royalelearn.learn.ddp import RunRecipe


class ShiftedAdvantages(RunRecipe):
    """A helper whose view of the rectangle has every advantage moved by one: it trains on rows
    rank 0 would not have handed it."""

    def build(self, **kwargs: Any) -> Any:
        replica = super().build(**kwargs)
        buffer = replica.buffer
        take = buffer.take_replica_columns

        def shifted(iteration: int, cycles: int, columns: Any) -> None:
            take(iteration, cycles, columns)
            buffer.advantage += np.float32(1.0)

        buffer.take_replica_columns = shifted  # type: ignore[method-assign]
        return replica


class FailsOnUpdate(RunRecipe):
    """A helper that raises when it is handed its first iteration."""

    def build(self, **kwargs: Any) -> Any:
        replica = super().build(**kwargs)

        def fail(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("planted: this helper cannot take its iteration")

        replica.buffer.take_replica_columns = fail  # type: ignore[method-assign]
        return replica


class SlowSecondHelper(RunRecipe):
    """Rank 2 builds for longer than one collective may wait, rank 1 at once: the ranks must not
    start their rendezvous until the slowest has built."""

    #: Seconds rank 2's build takes beyond the real one.
    DELAY_S = 15.0

    def build(self, **kwargs: Any) -> Any:
        import time

        if kwargs.get("rank") == 2:
            time.sleep(self.DELAY_S)
        return super().build(**kwargs)


class DiesInTheSecondReduce(RunRecipe):
    """A helper whose process ends with no word at its second sum of the gradients, as one the
    kernel killed would: no traceback reaches rank 0, only a closed connection and an exit code."""

    def build(self, **kwargs: Any) -> Any:
        import os

        from royalelearn.learn import ddp

        reduce = ddp.Peers.reduce_gradients
        calls = {"n": 0}

        def dying(peers: Any, params: Any) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                os._exit(3)
            reduce(peers, params)

        ddp.Peers.reduce_gradients = dying  # type: ignore[method-assign]
        return super().build(**kwargs)


class LastRankCannotBuild(RunRecipe):
    """The last helper raises while it builds; the others build and wait to be told to join."""

    def build(self, **kwargs: Any) -> Any:
        if kwargs.get("rank") == kwargs.get("world", 0) - 1:
            raise RuntimeError("planted: this helper cannot build")
        return super().build(**kwargs)


def collectives_rank(rank: int, world: int, store_path: str, outbox: Any) -> None:
    """One rank of ``test_learner_collectives``: each collective on parameters made to show what
    it must and must not do, and what this rank holds after it."""
    import torch

    from royalelearn.learn import ddp

    try:
        ddp._join("gloo", store_path, rank, world, "cpu", 30.0)
        peers = ddp.Peers(rank, world)
        both, one, neither = (torch.nn.Parameter(torch.zeros(3)) for _ in range(3))
        both.grad = torch.full((3,), float(rank + 1))
        if rank == world - 1:
            one.grad = torch.full((3,), 5.0)
        peers.reduce_gradients([both, one, neither])
        summed = [None if p.grad is None else p.grad.tolist() for p in (both, one, neither)]

        weights = [torch.nn.Parameter(torch.full((2, 2), float(rank))) for _ in range(2)]
        if rank == 0:
            with torch.no_grad():
                weights[0].copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
                weights[1].fill_(7.0)
        peers.broadcast_parameters(weights)
        sent = [w.detach().tolist() for w in weights]

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dense = torch.nn.Parameter(torch.full((2, 3), float(rank)))
                # A buffer stored transposed: a state-dict tensor that is not contiguous.
                self.register_buffer("strided", torch.full((3, 2), float(rank)).t())

        model = Model()
        if rank == 0:
            with torch.no_grad():
                model.dense.copy_(torch.arange(6.0).reshape(2, 3))
                model.strided.copy_(torch.arange(6.0).reshape(2, 3) * 10)
        assert not model.strided.is_contiguous()
        peers.broadcast_model(model)
        state = {k: v.tolist() for k, v in model.state_dict().items()}
        outbox.put((rank, {"summed": summed, "sent": sent, "state": state}))
        ddp._leave("gloo", broken=False)
    except BaseException as exc:  # pragma: no cover - reported to the test
        outbox.put((rank, {"error": repr(exc)}))
