"""The parent's half of a round: one batched forward per distinct policy.

A round arrives as a rectangle of slots with a ``group`` column saying who controls each seat.
The parent groups by that column, runs one forward per group, and writes the actions back in
slot order. Three properties are what this file is for, and each of them is a decision rather
than an implementation detail:

**One forward per distinct policy, not one per battle.** A round of a few hundred seats holds
at most a handful of policies -- the learner, and the snapshots the matchmaker put on the board
this iteration -- so grouping by policy turns a few hundred small forwards into a few large
ones. Group sizes change from round to round because assignments change at episode boundaries;
that costs a little kernel-shape churn and nothing else, and it is the price of binding one
policy to a battle for a whole episode, which is the thing that must not be given up.

**Ascending slot order inside a group.** Never arrival order, and never the order a dictionary
happened to iterate. The batch a policy sees is then a function of the slot indices alone, so a
worker that answered a millisecond later does not reorder anybody's rows.

**The uniforms come from a named stream, indexed by slot.** ``act/iteration/{i}/cycle/{t}`` is
drawn once per cycle as an ``(R,)`` vector and every shard of that cycle indexes its own slots
out of it. A sampled action is therefore a pure function of the master seed, the iteration, the
cycle, the slot and the logits -- not of how many rows shared the forward, and not of torch's
global generator. That is what makes a trajectory reproducible whatever ``rollout.overlap`` is
set to and whatever the farm's timing does.

Frozen snapshots run under ``torch.inference_mode`` in half precision. They are played against
and never trained from, so there is no autograd graph to build and no gradient to keep exponent
range for; fp16 is the right half precision here for the same reason bf16 is the right one for
the learner.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
from torch import Tensor

from royalegym.action import NOOP

from ..api.policy import ObsBatch
from ..api.rollout import GROUP_DEAD, GROUP_LEARNER, GROUP_SCRIPTED
from ..seeding import ACT_CYCLE, derive_generator, stream_path
from .buffer import _StagingRing, async_upload
from .decode import STOCHASTIC, decode_actions, parse_mode, resolve_decoder
from .distribution import MaskedCategorical, noop_checked_upstream, noop_violation_message
from .graphs import GraphedForward, bucket

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from collections.abc import Callable

    from ..api.ladder import SnapshotStore
    from ..api.policy import Actor, ActorCritic
    from ..api.rollout import RolloutRound, SlotPlan
    from .actor_critic import BehaviourSnapshot
    from .buffer import RectBuffer

__all__ = [
    "BatchedInference",
    "InferenceResult",
    "RectGather",
    "RoundStats",
    "frozen_dtype",
]


def frozen_dtype(device: torch.device) -> torch.dtype:
    """The precision a pool snapshot is played at on this device.

    Half on a device that has half-precision arithmetic in hardware, and float32 anywhere else:
    on a CPU, fp16 is an emulation and is slower than the thing it would be saving, so the whole
    test suite would pay for a speed-up it cannot have.
    """
    return torch.float16 if device.type == "cuda" else torch.float32


class RectGather:
    """Observations for arbitrary cells of the rectangle, unpacked on the device.

    The minibatch path has its own gather, which also carries the scalar columns; this is the
    one the parent uses everywhere else -- the rollout forward, the whole-iteration critic pass,
    and the critic pass over the observation a truncated episode ended on. All three want the
    same thing and none of them wants an action or an advantage.

    The rows a cell's frame stack reaches, which of them are live, and the static planes that are
    scattered into every frame are the rectangle's own rules, asked of the rectangle rather than
    restated here: a second copy of the liveness rule is a second answer to "does this frame
    belong to this episode", and the one that is wrong would be silent.
    """

    def __init__(self, buffer: RectBuffer, *, rows: int, staging_slots: int = 4) -> None:
        self.buffer = buffer
        self.device = buffer.device
        self.capacity = max(1, int(rows))
        self.frames = buffer.frame_stack
        self.row_bytes = buffer.layout.row_bytes
        self._ring = _StagingRing(
            staging_slots, self.capacity, self.frames, self.row_bytes, self.device
        )

    def observations(
        self,
        cycles: np.ndarray,
        slots: np.ndarray,
        *,
        current: np.ndarray | None = None,
    ) -> ObsBatch:
        """The stacked observation of each ``(cycle, slot)``, on the device.

        ``current`` replaces frame zero with packed rows of the caller's own -- the observation
        a truncated episode ended on, which is not in the rectangle, because what the rectangle
        holds at that cell is the first observation of the next episode. The history frames
        behind it are still the rectangle's, which is what makes the stack the one the episode
        actually ended with.
        """
        cycles = np.asarray(cycles, dtype=np.int64)
        slots = np.asarray(slots, dtype=np.int64)
        count = int(cycles.size)
        if count > self.capacity:
            raise ValueError(
                f"this gather stages {self.capacity} rows at a time and was asked for {count}"
            )
        rows, live = self.buffer._stack_rows(cycles, slots)
        slab, view = self._ring.next()
        staged = view[:count]
        np.take(
            self.buffer.obs_view,
            rows.reshape(-1),
            axis=0,
            out=staged.reshape(count * self.frames, self.row_bytes),
        )
        if current is not None:
            staged[:, 0] = current
        if not live.all():
            staged[~live] = 0
        raw = slab[:count].to(self.device, non_blocking=async_upload(self.device))
        self._ring.copied()
        out = self.buffer._empty_obs(count)
        self.buffer.codec.unpack_to_device(raw, self.buffer._statics(), out)
        return out


class RoundStats(NamedTuple):
    """What the rollout forwards of one iteration cost and what the policy looked like in them.

    Sums rather than means, so that draining them at the iteration boundary is an addition and
    the mean is taken once, over the samples it is a mean of. ``rows`` counts the learner's own
    seats: a frozen opponent's entropy belongs to the run that trained it.
    """

    rows: int
    forwards: int
    rounds: int
    seconds: float
    entropy: float
    p_noop: float
    n_legal: float
    #: The three below are over the rows whose mask offered more than the no-op, and they are
    #: separate sums rather than a ratio because the mean has to be taken over the rows it is a
    #: mean of. ``hold_lift`` is the sum of p(no-op) * n_legal: each row's hold mass against the
    #: uniform baseline of its OWN width, so averaging them is an average of comparable numbers.
    choice_rows: int
    hold: float
    hold_lift: float
    choice_n_legal: float
    #: Sums for the WITHIN-iteration spread of the hold gap, and for the part of it that the
    #: legal-set size explains. A constant bias moves the gap by a constant, so a spread that
    #: survives removing log(n_legal) is the policy holding differently in different states --
    #: the only question left about the 2026-09-23 result. Five sums rather than one, because
    #: the spread of p(no-op) alone is confounded by the legal set and would read as learning.
    gap: float
    gap_sq: float
    legal_log: float
    legal_log_sq: float
    gap_legal_log: float


class InferenceResult(NamedTuple):
    """One round's answer, in the round's own slot order.

    ``log_probs`` is written for the learner's seats and left at zero elsewhere: a frozen or
    scripted seat's transition is not trained on, and a log-probability from another policy's
    parameters would be an importance ratio against a denominator nothing ever optimised.
    """

    actions: np.ndarray
    log_probs: np.ndarray


class BatchedInference:
    """The policy side of the round protocol.

    Holds the gather, the learner's network, the snapshot store the frozen opponents are loaded
    from, and the plan that says which snapshot a group index means. It draws its own uniforms
    unless it is handed some, so that the stream a sampled action comes from is a property of
    this object rather than of whoever called it.
    """

    def __init__(
        self,
        buffer: RectBuffer,
        model: ActorCritic,
        *,
        master_seed: int,
        snapshots: SnapshotStore | None = None,
        device: torch.device | str | None = None,
        staging_slots: int = 4,
        opponent_mode: str = "stochastic",
        cuda_graphs: bool = False,
    ) -> None:
        self.buffer = buffer
        self.model = model
        #: How a frozen opponent's seats pick their action (``learn/decode.py``); the learner's
        #: seats always sample, since that is the policy the update trains.
        parse_mode(opponent_mode)
        resolve_decoder(opponent_mode)  # a plugin that cannot be found stops the run here
        self.opponent_mode = opponent_mode
        self.snapshots = snapshots
        self.master_seed = int(master_seed)
        self.device = torch.device(device) if device is not None else buffer.device
        self.n_slots = buffer.n_slots
        self.gather = RectGather(buffer, rows=self.n_slots, staging_slots=staging_slots)
        self.plan: SlotPlan | None = None
        self.iteration = 0
        #: The actor the learner's seats sample from. The live one until a behaviour snapshot is
        #: set, which is what overlapped collection does at every iteration boundary.
        self.behaviour: BehaviourSnapshot | None = None
        self._uniforms: np.ndarray | None = None
        self._uniform_cycle = -1
        self._stats = _StatAccumulator()
        # What goes up to the device each forward, staged in pinned memory so the copy does not
        # wait for the stream. One of each is enough: every forward ends in the blocking read of
        # its actions, which cannot complete before the copies queued ahead of it have.
        pin = self.device.type == "cuda" and torch.cuda.is_available()
        self._uniform_staging = torch.empty(self.n_slots, dtype=torch.float32, pin_memory=pin)
        self._choice_staging = torch.empty(self.n_slots, dtype=torch.int64, pin_memory=pin)
        #: ``rollout.cuda_graphs`` (``learn/graphs.py``): each policy's forward at a bucketed
        #: batch size, replayed. Off a CUDA device the same buffers are called directly.
        self.cuda_graphs = bool(cuda_graphs)
        self._capture = self.device.type == "cuda"
        self._graphs: dict[tuple[Any, ...], GraphedForward] = {}
        self._graph_pool = (
            torch.cuda.graph_pool_handle() if self.cuda_graphs and self._capture else None
        )
        #: True while the rounds are collected beside an update (``rollout.overlap``, on the
        #: collection thread): no graph is captured then, see ``prepare_overlap``.
        self._defer_capture = False
        #: The forwards a deferred round found without a graph: (key, size) -> (actor, fn, obs).
        self._misses: dict[tuple[Any, ...], tuple[Any, Callable[[ObsBatch], Tensor], ObsBatch]] = {}

    # -- the iteration ------------------------------------------------------

    def begin_iteration(
        self,
        plan: SlotPlan,
        *,
        behaviour: BehaviourSnapshot | None = None,
        defer_capture: bool = False,
    ) -> None:
        """Take the iteration's opening table and, with overlap, the actor to sample from.

        The plan is what turns a non-negative group index into a snapshot id: the workers carry
        one byte per slot and the parent owns the table it indexes. ``defer_capture`` is for
        rounds collected beside an update: no CUDA graph is captured in them (see
        ``prepare_overlap``).
        """
        self.plan = plan
        self.iteration = plan.iteration
        self.behaviour = self._behaviour_held(behaviour)
        self._defer_capture = bool(defer_capture)
        self._uniforms = None
        self._uniform_cycle = -1
        self._prune(self.behaviour if self.behaviour is not None else self.model, plan)

    def prepare_overlap(self, plan: SlotPlan, behaviour: BehaviourSnapshot) -> BehaviourSnapshot:
        """Ready the graphs the next overlapped collection will replay, on the calling thread,
        before the update starts beside it. Returns the behaviour actor to collect with.

        A capture must not overlap the update. A capture on one thread and an update on another
        fail together in ways no capture mode prevents: the update's first critic pass (a conv
        the process has not run before, at a shape it has not seen) raised "operation not
        permitted when stream is capturing" on molab while the collection thread captured. So
        under overlap the collection thread captures nothing: every graph is captured here,
        while nothing else runs. That is the learner's at every size it has used, for the
        behaviour actor this collection samples from, and every graph the last overlapped
        collection found missing, for the opponents still resident. A forward that still finds
        no graph runs as it would without graphs, and is captured at the next call.
        """
        held = self._behaviour_held(behaviour)
        assert held is not None
        if not self.cuda_graphs:
            self._misses.clear()
            return held
        templates: dict[int, ObsBatch] = {}
        for (*_, size), entry in self._graphs.items():
            templates.setdefault(size, entry.inputs)
        learner_sizes = {key[-1] for key in self._graphs if key[0] == "learner"}
        for key, (_keep, _fn, obs) in self._misses.items():
            templates.setdefault(key[-1], obs)
            if key[0] == "learner":
                learner_sizes.add(key[-1])
        self._prune(held, plan)
        wanted: dict[tuple[Any, ...], tuple[Any, Callable[[ObsBatch], Tensor]]] = {
            ("learner", size): (held, held.logits) for size in sorted(learner_sizes)
        }
        resident = set(plan.resident_snapshots)
        for key, (keep, fn, _obs) in self._misses.items():
            if key[0] == "frozen" and key[1] in resident:
                wanted.setdefault(key, (keep, fn))
        self._misses.clear()
        for key, (keep, fn) in wanted.items():
            entry = self._graphs.get(key)
            if entry is not None and entry.keep is keep:
                continue
            self._graphs[key] = GraphedForward(
                fn,
                templates[key[-1]],
                key[-1],
                keep=keep,
                capture=self._capture,
                pool=self._graph_pool,
            )
        return held

    def _prune(self, actor: Any, plan: SlotPlan) -> None:
        """Drop each graph whose actor will not play this iteration: a graph holds its actor."""
        resident = set(plan.resident_snapshots)
        for key in list(self._graphs):
            if (key[0] == "learner" and self._graphs[key].keep is not actor) or (
                key[0] == "frozen" and key[1] not in resident
            ):
                del self._graphs[key]
        if not self._graphs and self._graph_pool is not None:
            # Every graph that shared the pool is gone, so the pool is waiting to be released,
            # and a capture into it fails an assertion inside the caching allocator (graphs
            # captured into a released pool). The next capture takes a fresh one.
            self._graph_pool = torch.cuda.graph_pool_handle()

    def _behaviour_held(self, behaviour: BehaviourSnapshot | None) -> BehaviourSnapshot | None:
        """The behaviour snapshot this iteration samples from, as one object across iterations.

        Each overlapped iteration brings a new snapshot. Its weights are copied into the one held
        since the first, in place, so the learner's CUDA graphs, which read that object's
        parameters, replay the new weights rather than being captured again on the collection
        thread every iteration. The snapshot handed in is the update's, and is left as it is.
        """
        if behaviour is None:
            return None
        held = getattr(self, "_behaviour", None)
        if held is behaviour:
            return held
        if held is None or held.transform is not behaviour.transform:
            self._behaviour = type(behaviour)(behaviour.actor, behaviour.transform)
            return self._behaviour
        with torch.no_grad():
            mine = held.actor.state_dict()
            for name, value in behaviour.actor.state_dict().items():
                mine[name].copy_(value)
        return held

    def uniforms(self, cycle: int) -> np.ndarray:
        """The ``(R,)`` uniform vector of one cycle, drawn once and shared by its shards.

        A cycle is several shard-rounds, each covering its own slots, and all of them index this
        one vector. Drawing per shard would make an action depend on how the battles were
        distributed over the workers.
        """
        if self._uniforms is None or self._uniform_cycle != cycle:
            path = stream_path(ACT_CYCLE, iteration=self.iteration, cycle=cycle)
            self._uniforms = derive_generator(self.master_seed, path).random(
                self.n_slots, dtype=np.float32
            )
            self._uniform_cycle = cycle
        return self._uniforms

    # -- one round ----------------------------------------------------------

    def act(self, round_: RolloutRound, uniforms: np.ndarray | None = None) -> InferenceResult:
        """Answer one shard-round: one forward per distinct policy, in slot order.

        The round's policy rows are gathered, decoded and given their uniforms once, and each
        policy's forward reads its own contiguous part of that batch. Every policy's actions,
        log-probabilities and no-op check come home in ONE copy at the end: a read per policy
        made the host wait for the device once per opponent in the round, so the launches of
        one policy's forward never overlapped the work of the one before.
        """
        started = time.perf_counter()
        draw = self.uniforms(round_.cycle) if uniforms is None else np.asarray(uniforms)
        slots = np.asarray(round_.slots, dtype=np.int64)
        group = np.asarray(round_.group)
        actions = np.zeros(slots.size, dtype=np.int64)
        log_probs = np.zeros(slots.size, dtype=np.float32)
        # A row is routed on what its worker REPORTED, never on what the plan intended for it.
        # `valid` is false where the worker wrote nothing this round -- it died, it timed out,
        # or it is being restarted -- and the cell it did not write holds whatever the
        # rectangle held before, which for a fresh iteration is zeros. Reading one of those
        # would hand the policy an observation with no legal action in it, including the no-op
        # the environment always sets, and the first thing to notice would be the no-op
        # refusal read back with the actions (the distribution's own message) rather than the
        # worker that stopped. The action left behind
        # is the no-op, which is what a seat that could not be asked should do.
        live = np.asarray(round_.valid, dtype=bool)
        # The worker fills its own scripted seats, and a dead worker's slots have no observation
        # to read. Neither is a policy the parent holds.
        groups = [
            gid
            for gid in sorted(int(value) for value in np.unique(group[live]))
            if gid not in (GROUP_SCRIPTED, GROUP_DEAD)
        ]
        if not groups:
            self._stats.round(forwards=0, seconds=time.perf_counter() - started)
            return InferenceResult(actions=actions, log_probs=log_probs)
        parts = [np.flatnonzero((group == gid) & live) for gid in groups]
        order = np.concatenate(parts)
        row_slots = slots[order]
        batch = self.gather.observations(
            np.full(order.size, round_.cycle, dtype=np.int64), row_slots
        )
        drawn = self._up(self._uniform_staging, draw[row_slots])
        home: list[Tensor] = []
        flags: list[Tensor] = []
        start = 0
        for gid, rows in zip(groups, parts, strict=True):
            stop = start + rows.size
            obs = ObsBatch(*(None if t is None else t[start:stop] for t in batch))
            u = drawn[start:stop]
            if gid == GROUP_LEARNER:
                chosen, chosen_log_probs = self._act_learner(
                    obs, u, self._choice_rows(round_.cycle, slots[rows])
                )
                home += [chosen, chosen_log_probs.contiguous().view(torch.int32).to(torch.int64)]
            else:
                actor = self._snapshot(gid)  # refuses a group the plan does not name
                assert self.plan is not None
                name = self.plan.resident_snapshots[gid]
                home.append(self._act_frozen(actor, obs, u, name))
            flags.append(_noop_flag(obs.mask))
            start = stop
        with torch.inference_mode():
            host = _numpy(torch.cat(home + flags), np.int64)
        if not host[host.size - len(flags) :].all():
            raise AssertionError(noop_violation_message(batch.mask))
        at = 0
        for gid, rows in zip(groups, parts, strict=True):
            actions[rows] = host[at : at + rows.size]
            at += rows.size
            if gid == GROUP_LEARNER:
                # The log-probabilities crossed as their own bit patterns: the same floats.
                bits = host[at : at + rows.size].astype(np.int32)
                log_probs[rows] = bits.view(np.float32)
                at += rows.size
        self._stats.round(forwards=len(groups), seconds=time.perf_counter() - started)
        return InferenceResult(actions=actions, log_probs=log_probs)

    def _act_learner(
        self, obs: ObsBatch, uniforms: Tensor, choice_rows: np.ndarray
    ) -> tuple[Tensor, Tensor]:
        """Sample the learner's seats, and record what the policy looked like doing it.

        Under ``no_grad`` and not ``inference_mode``: the actor sampled from here is the one the
        update differentiates, and a tensor produced in inference mode carries a flag that
        refuses to take part in a later autograd graph. Returns ``(actions, log_probs)`` on the
        device; the policy statistics wait on the device until the iteration's row is built,
        after the update.
        """
        actor: Any = self.behaviour if self.behaviour is not None else self.model
        with torch.no_grad(), noop_checked_upstream():
            logits = self._logits(("learner",), actor, actor.logits, obs)
            distribution = MaskedCategorical(logits.float(), obs.mask)
            actions = distribution.sample(uniforms)
            log_probs = distribution.log_prob(actions)
            self._stats.policy(
                distribution,
                actions.numel(),
                self._up(self._choice_staging, choice_rows),
                int(choice_rows.size),
            )
        return actions, log_probs

    def _act_frozen(
        self, actor: Actor, obs: ObsBatch, uniforms: Tensor, name: str = ""
    ) -> Tensor:
        """A pool opponent's seats, decoded by ``opponent_mode``, as actions on the device.
        Never differentiated."""
        mode = getattr(self, "opponent_mode", STOCHASTIC)
        with torch.inference_mode(), noop_checked_upstream():
            logits = self._logits(("frozen", name), actor, actor.logits, obs)
            distribution = MaskedCategorical(logits.float(), obs.mask)
            if mode == STOCHASTIC:
                return distribution.sample(uniforms)
            return decode_actions(distribution, mode, uniforms, vector=obs.vector)

    def _logits(
        self, key: tuple[Any, ...], keep: Any, fn: Callable[[ObsBatch], Tensor], obs: ObsBatch
    ) -> Tensor:
        """``fn(obs)``: through the graph of ``key`` at ``obs``'s bucket under
        ``rollout.cuda_graphs``, captured on first use and again when ``keep`` (the actor) is
        another object than the one it was captured on; else called."""
        size = bucket(int(obs.mask.shape[0])) if self.cuda_graphs else None
        if size is None:
            return fn(obs)
        entry = self._graphs.get((*key, size))
        if entry is None or entry.keep is not keep:
            if self._defer_capture:
                # Beside an update: not captured now, but by the next prepare_overlap.
                self._misses[(*key, size)] = (keep, fn, obs)
                return fn(obs)
            entry = GraphedForward(
                fn, obs, size, keep=keep, capture=self._capture, pool=self._graph_pool
            )
            self._graphs[(*key, size)] = entry
        return entry(obs)

    def _up(self, staging: Tensor, values: np.ndarray) -> Tensor:
        """``values`` on the device, through ``staging``, in a copy that does not wait."""
        staged = staging[: values.size]
        staged.numpy()[...] = values
        out = torch.empty(values.size, dtype=staging.dtype, device=self.device)
        # Asynchronous on CUDA only: elsewhere the next call refills ``staging`` with nothing to
        # wait on (see ``async_upload``).
        out.copy_(staged, non_blocking=async_upload(self.device))
        return out

    def _choice_rows(self, cycle: int, slots: np.ndarray) -> np.ndarray:
        """Which of these rows offered more than the no-op, counted from the stored mask bits.

        Counted on the host from the same bytes the device decodes, so the policy statistics can
        select the choice rows with an index instead of a mask: a boolean mask is a read-back,
        because the size of what it selects is only known once the device has counted it.
        """
        layout = self.buffer.codec.layout
        rows = self.buffer._stack_rows(np.full(slots.size, cycle, dtype=np.int64), slots)[0][:, 0]
        packed = self.buffer.obs_view[rows, layout.mask_start : layout.mask_stop]
        bits = np.unpackbits(packed, axis=1, count=layout.n_actions, bitorder="little")
        return np.flatnonzero(bits.sum(axis=1) > 1)

    def _snapshot(self, group: int) -> Actor:
        """The frozen actor a group index names, through the plan's resident table."""
        if self.plan is None:
            raise RuntimeError(
                "a round carried a pool opponent before begin_iteration() was given the plan "
                "that says which snapshot its group index means"
            )
        if self.snapshots is None:
            raise RuntimeError(
                "a round carried a pool opponent and this inference was built without a "
                "snapshot store to load one from"
            )
        resident = self.plan.resident_snapshots
        if not 0 <= group < len(resident):
            raise IndexError(
                f"a round carried group {group}, and this iteration's plan made "
                f"{len(resident)} snapshots resident"
            )
        actor = self.snapshots.get(resident[group], self.device)
        dtype = frozen_dtype(self.device)
        if dtype is not torch.float32:
            actor.autocast_dtype = dtype  # type: ignore[attr-defined]
        return actor

    # -- what it cost -------------------------------------------------------

    def drain_stats(self) -> RoundStats:
        """The rollout forwards since the last drain, and the accumulator reset."""
        return self._stats.drain()


class _StatAccumulator:
    """Running sums over the rounds of one iteration."""

    __slots__ = (
        "_pending",
        "choice_n_legal",
        "choice_rows",
        "entropy",
        "forwards",
        "gap",
        "gap_legal_log",
        "gap_sq",
        "hold",
        "hold_lift",
        "legal_log",
        "legal_log_sq",
        "n_legal",
        "p_noop",
        "rounds",
        "rows",
        "seconds",
    )

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        #: Per round, not yet read: the float32, float64 and int64 sums, the host's count of
        #: choice rows, the decoded masks' own choice flags, and the index the sums were taken on.
        self._pending: list[tuple[Tensor, Tensor, Tensor, int, Tensor, Tensor]] = []
        self.rows = 0
        self.forwards = 0
        self.rounds = 0
        self.seconds = 0.0
        self.entropy = 0.0
        self.p_noop = 0.0
        self.n_legal = 0.0
        self.choice_rows = 0
        self.hold = 0.0
        self.hold_lift = 0.0
        self.choice_n_legal = 0.0
        self.gap = 0.0
        self.gap_sq = 0.0
        self.legal_log = 0.0
        self.legal_log_sq = 0.0
        self.gap_legal_log = 0.0

    def round(self, *, forwards: int, seconds: float) -> None:
        self.forwards += forwards
        self.rounds += 1
        self.seconds += seconds

    def policy(
        self,
        distribution: MaskedCategorical,
        rows: int,
        choice_index: Tensor | None = None,
        choice_count: int | None = None,
    ) -> None:
        """The learner's own rows only: a frozen opponent's entropy is not this run's.

        Every sum is computed here, on the device, exactly as it always was; only the reading of
        it waits for ``drain``, which reads a whole iteration's rounds in five copies (three of
        sums, two for the row-by-row check) instead of twelve reads a round, each of which waited
        for the stream. The rollout passes the choice rows as the host's own index
        (``choice_index``, ``choice_count``), which picks the same rows in the same order as the
        device's mask would, without asking the device how many there are. A caller without one
        gets them from the mask, and pays that one read.
        """
        self.rows += rows
        p_noop = distribution.p_noop()
        n_legal = distribution.n_legal()
        offered = n_legal > 1
        if choice_index is None:
            choice_index = torch.nonzero(offered).view(-1)
            choice_count = int(choice_index.numel())
        assert choice_count is not None
        # A row with one legal action holds with probability 1 and lifts by exactly 1, whatever
        # the policy is. Nine decisions in ten are that row on this environment, so a mean over
        # every row would report the elixir curve dragging a concentrated policy back towards
        # uniform -- the same defect that took `noop_entropy` and `entropy_normalised` onto
        # choice rows only.
        held = p_noop.index_select(0, choice_index)
        widths = n_legal.index_select(0, choice_index).to(held.dtype)
        # float64 on the device, as everywhere else here, except on MPS, which has none: there
        # these two go to the host first. That read waits for the device, so CUDA must not take
        # it -- its rounds read nothing until ``drain``.
        on_host = held.device.type == "mps"
        gap = distribution.hold_gap().index_select(0, choice_index)
        gap = (gap.cpu() if on_host else gap).to(torch.float64)
        legal_log = (widths.cpu() if on_host else widths).to(torch.float64).log()
        self._pending.append(
            (
                torch.stack(
                    [
                        distribution.entropy().sum(),
                        p_noop.sum(),
                        held.sum(),
                        (held * widths).sum(),
                        widths.sum(),
                    ]
                ),
                torch.stack(
                    [
                        gap.sum(),
                        (gap * gap).sum(),
                        legal_log.sum(),
                        (legal_log * legal_log).sum(),
                        (gap * legal_log).sum(),
                    ]
                ),
                torch.stack([n_legal.sum(), offered.sum()]),
                int(choice_count),
                offered,
                choice_index,
            )
        )

    def _read_pending(self) -> None:
        """The rounds' device sums, read and added in the order they were taken.

        Each field is added up round by round in Python floats, as it was when every round read
        its own sums, so the totals are the same numbers. The rows the statistics took as choice
        rows are checked here, row by row, against the decoded masks': the two come from the
        same stored bits by different routes, and a disagreement -- another row counted, or the
        right count over the wrong rows -- means the statistics were taken over the wrong rows.
        """
        if not self._pending:
            return
        f32 = torch.stack([entry[0] for entry in self._pending]).tolist()
        f64 = torch.stack([entry[1] for entry in self._pending]).tolist()
        i64 = torch.stack([entry[2] for entry in self._pending]).tolist()
        offered = torch.cat([entry[4] for entry in self._pending]).tolist()
        indices = torch.cat([entry[5] for entry in self._pending]).tolist()
        taken, cut = [], 0
        for entry in self._pending:
            taken.append(indices[cut : cut + entry[5].numel()])
            cut += entry[5].numel()
        start = 0
        for index, (singles, doubles, counts, host_choice) in enumerate(
            zip(f32, f64, i64, (entry[3] for entry in self._pending), strict=True)
        ):
            rows = self._pending[index][4].shape[0]
            device_rows = [i for i, flag in enumerate(offered[start : start + rows]) if flag]
            start += rows
            entropy, p_noop, hold, hold_lift, choice_n_legal = singles
            gap, gap_sq, legal_log, legal_log_sq, gap_legal_log = doubles
            n_legal, _device_count = counts
            if device_rows != taken[index] or len(device_rows) != host_choice:
                raise AssertionError(
                    f"rollout round {index} of this iteration: the decoded masks offered a choice "
                    f"on rows {device_rows[:16]} and the statistics were taken over rows "
                    f"{taken[index][:16]}; the codec and the host read the mask differently"
                )
            self.entropy += entropy
            self.p_noop += p_noop
            self.n_legal += float(n_legal)
            self.choice_rows += host_choice
            self.hold += hold
            self.hold_lift += hold_lift
            self.choice_n_legal += choice_n_legal
            self.gap += gap
            self.gap_sq += gap_sq
            self.legal_log += legal_log
            self.legal_log_sq += legal_log_sq
            self.gap_legal_log += gap_legal_log
        self._pending = []

    def drain(self) -> RoundStats:
        self._read_pending()
        stats = RoundStats(
            rows=self.rows,
            forwards=self.forwards,
            rounds=self.rounds,
            seconds=self.seconds,
            entropy=self.entropy,
            p_noop=self.p_noop,
            n_legal=self.n_legal,
            choice_rows=self.choice_rows,
            hold=self.hold,
            hold_lift=self.hold_lift,
            choice_n_legal=self.choice_n_legal,
            gap=self.gap,
            gap_sq=self.gap_sq,
            legal_log=self.legal_log,
            legal_log_sq=self.legal_log_sq,
            gap_legal_log=self.gap_legal_log,
        )
        self._reset()
        return stats


def _noop_flag(mask: Tensor) -> Tensor:
    """``(1,)`` int64: whether every row has its no-op, to ride home with the actions."""
    return mask[:, NOOP].all().to(torch.int64).view(1)


def _numpy(tensor: Tensor, dtype: Any) -> np.ndarray:
    """A tensor as a plain numpy array of its own.

    The copy is not incidental: the frozen path produces its tensors inside
    ``torch.inference_mode``, and an array that aliased one of those would outlive the guard
    holding a view of memory the allocator is free to reuse.
    """
    return tensor.detach().to("cpu").numpy().astype(dtype, copy=True)
