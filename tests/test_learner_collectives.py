"""The collectives of ``rollout.learner_gpus`` (``learn/ddp.py`` ``Peers``) on their own: two
processes over gloo, each holding parameters made to show what a collective must and must not do.

- the gradient sum lands on rank 0, and a parameter no rank gave a gradient keeps None there:
  Adam skips a None gradient and steps on a zero one, so a zero in its place would move it. The
  update tests step with SGD, which a zero does not move, so only this test sees that;
- rank 0's parameters reach every rank after its step;
- rank 0's state dict reaches every rank at the start of an update, a tensor that is not
  contiguous included.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import pytest

pytest.importorskip("torch")


def _run(world: int) -> dict[int, dict[str, Any]]:
    import multiprocessing as mp

    import ddp_support

    context = mp.get_context("spawn")
    outbox = context.Queue()
    with tempfile.TemporaryDirectory() as folder:
        store = os.path.join(folder, "store")
        procs = [
            context.Process(
                target=ddp_support.collectives_rank, args=(rank, world, store, outbox), daemon=True
            )
            for rank in range(world)
        ]
        for process in procs:
            process.start()
        results = dict(outbox.get(timeout=120) for _ in range(world))
        for process in procs:
            process.join(30)
    for rank, result in results.items():
        assert "error" not in result, (rank, result)
    return results


def test_each_collective_does_what_the_update_needs_of_it() -> None:
    """Plant: give every parameter a gradient in the sum, and the one no rank touched comes
    back as zeros on rank 0; stage the strided buffer for its broadcast and never copy it back,
    and rank 1 keeps its own.

    The staging itself is NCCL's requirement, which refuses a tensor that is not contiguous.
    gloo sends the strided buffer's storage as it is, which is right when both ranks lay it out
    alike, so leaving the staging out cannot be seen here."""
    results = _run(2)
    zero, one = results[0], results[1]
    # The sum: both ranks' on rank 0, the one rank's alone, and None where no rank gave one.
    assert zero["summed"] == [[3.0, 3.0, 3.0], [5.0, 5.0, 5.0], None]
    # Rank 0's parameters after its step, on every rank.
    expected = [[[1.0, 2.0], [3.0, 4.0]], [[7.0, 7.0], [7.0, 7.0]]]
    assert zero["sent"] == one["sent"] == expected
    # Rank 0's state dict on every rank, the strided buffer with it.
    assert one["state"] == zero["state"]
    assert one["state"]["strided"] == [[0.0, 10.0, 20.0], [30.0, 40.0, 50.0]]


def test_a_helper_leaves_ctrl_c_to_rank_0_before_anything_else(monkeypatch) -> None:
    """First, before the build: a helper that dies of a terminal Ctrl-C fails the update that
    rank 0 was finishing so it could write its checkpoint."""
    from types import SimpleNamespace

    from royalelearn.learn import ddp

    calls: list[str] = []
    sent: list[tuple[Any, ...]] = []

    def build(**_kwargs: Any) -> None:
        calls.append("build")
        raise RuntimeError("no replica here")

    monkeypatch.setattr(ddp, "_ignore_ctrl_c", lambda: calls.append("ctrl-c"))
    ddp._helper_main(
        1,
        2,
        "gloo",
        "",
        SimpleNamespace(build=build),
        "cpu",
        None,
        SimpleNamespace(put=sent.append),
        1.0,
    )
    assert calls == ["ctrl-c", "build"]
    assert sent[0][0] == "failed" and "no replica here" in sent[0][2]


def test_the_helpers_ctrl_c_is_ignored() -> None:
    import signal

    from royalelearn.learn import ddp

    before = signal.getsignal(signal.SIGINT)
    try:
        ddp._ignore_ctrl_c()
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, before)
