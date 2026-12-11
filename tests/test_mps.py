"""Training on Apple's GPU (MPS): no float64 on the device, and no unfenced asynchronous copy.

MPS runs a ``non_blocking`` copy asynchronously, like CUDA, but only CUDA's copies are fenced by
the staging ring's events. A copy left running while its staging is refilled hands the device the
next minibatch's rows. CI has no MPS device, so the copies are faked here the way MPS runs them:
a ``non_blocking`` copy only reads its source when the queue is flushed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from royalelearn.identity import describe_device  # noqa: E402
from royalelearn.learn.buffer import _StagingRing, async_upload  # noqa: E402
from royalelearn.learn.distribution import MaskedCategorical  # noqa: E402
from royalelearn.learn.inference import BatchedInference, _StatAccumulator  # noqa: E402
from royalelearn.learn.returns import _as_float64  # noqa: E402

CPU = torch.device("cpu")
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")


@pytest.fixture
def copies_run_later(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """``Tensor.copy_`` as MPS runs it: a ``non_blocking`` one waits in a queue; the returned
    function runs the queue, reading each source as it is then."""
    queued: list[tuple[torch.Tensor, torch.Tensor]] = []
    real = torch.Tensor.copy_

    def copy_(self: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
        if non_blocking:
            queued.append((self, src))
            return self
        return real(self, src)

    def flush() -> None:
        for dst, src in queued:
            real(dst, src)
        queued.clear()

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    return flush


def test_an_upload_is_asynchronous_only_on_cuda() -> None:
    # A torch.device needs no hardware, so every class is asked here.
    assert async_upload(torch.device("cuda")) and async_upload("cuda:1")
    assert not async_upload(CPU) and not async_upload(torch.device("mps"))


def test_a_staged_column_is_whole_when_its_slot_is_refilled(copies_run_later) -> None:
    ring = _StagingRing(1, 4, 1, 1, CPU, columns=True)
    ring.next()
    first = ring.column("actions", np.arange(4), CPU)
    ring.copied()
    ring.next()  # the one slot again: off CUDA there is no event to wait for
    ring.column("actions", np.full(4, -1), CPU)
    ring.copied()
    copies_run_later()
    assert first.tolist() == [0, 1, 2, 3]


def test_an_inference_upload_is_whole_when_its_staging_is_refilled(copies_run_later) -> None:
    staging = torch.empty(4, dtype=torch.int64)
    holder = SimpleNamespace(device=CPU)
    first = BatchedInference._up(holder, staging, np.arange(4))
    BatchedInference._up(holder, staging, np.full(4, -1))
    copies_run_later()
    assert first.tolist() == [0, 1, 2, 3]


def test_every_upload_asks_async_upload() -> None:
    """The two slab copies (``Tensor.to``) return the slab itself on the CPU, so the fake above
    cannot reach them: every ``non_blocking`` in the package goes through the one predicate."""
    package = Path(__file__).resolve().parents[1] / "royalelearn"
    sites = [
        (path.name, line.strip())
        for path in package.rglob("*.py")
        for line in path.read_text(encoding="utf-8").splitlines()
        if "non_blocking=" in line
    ]
    assert len(sites) == 4, sites
    assert all("non_blocking=async_upload(" in line for _name, line in sites), sites


def test_the_rollout_statistics_read_nothing_back_off_mps(monkeypatch) -> None:
    """Only MPS takes the float64 sums to the host. On CUDA that read would wait for the device
    in every round; the rounds' sums are read once, at ``drain``."""
    probs = torch.full((3, 5), 0.2)
    mask = torch.ones((3, 5), dtype=torch.bool)
    mask[1, 2:] = False
    dist = MaskedCategorical(probs.log(), mask)
    reads: list[str] = []
    real = torch.Tensor.cpu

    def cpu(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        reads.append(str(self.device))
        return real(self, *args, **kwargs)

    stats = _StatAccumulator()
    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    stats.policy(dist, rows=3)
    assert reads == []


def test_mps_is_a_device_class_of_its_own() -> None:
    assert describe_device("mps").startswith("mps:")
    assert describe_device("cpu").startswith("cpu:")


@needs_mps
def test_an_upload_to_mps_is_complete_when_it_returns() -> None:
    values = np.arange(1 << 20)
    staging = torch.empty(values.size, dtype=torch.int64)
    out = BatchedInference._up(SimpleNamespace(device=torch.device("mps")), staging, values)
    staging.numpy()[...] = -1  # the next call refills the same staging tensor
    assert torch.equal(out.cpu(), torch.from_numpy(values))


@needs_mps
def test_the_rollout_statistics_sum_in_float64_on_mps() -> None:
    probs = torch.full((2, 4), 0.25, device="mps")
    dist = MaskedCategorical(probs.log(), torch.ones((2, 4), dtype=torch.bool, device="mps"))
    stats = _StatAccumulator()
    stats.policy(dist, rows=2)
    assert stats.drain() is not None


@needs_mps
def test_returns_read_an_mps_tensor_as_float64_on_the_host() -> None:
    values = torch.arange(4, dtype=torch.float32, device="mps")
    out = _as_float64(values)
    assert out.dtype == np.float64
    assert out.tolist() == [0.0, 1.0, 2.0, 3.0]
