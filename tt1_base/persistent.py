"""tt-1-Base Persistent Mode Runtime Harness (O(1) Long-Horizon Autonomous Execution).

Unlike Transformer persistent agents (which suffer compounding O(N) context bills and lossy
text compaction over multi-hour runs), tt-1-Base executes persistent workflows natively with:
  1. Constant O(1) 3D Synaptic State Memory (zero KV-cache growth over hours/millions of tokens).
  2. Pinned non-decaying SYSTEM/GOAL slot + live mid-run user steering (`steer()`).
  3. Sub-millisecond KB-scale Milestone Brain Snapshots (`snapshot()` / `rollback()`) for
     automatic zero-pollution dead-end backtracking on stall detection.
  4. Zero-VRAM EpisodicArchive for retrospective exact log/artifact recall.
  5. Strict multi-tenant privacy isolation (task-local fast weights auto-reset on exit).
"""

from __future__ import annotations

import copy
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import torch

from .archive import EpisodicArchive
from .config import RoleID
from .model import BrainSnapshot, TT1BlockState, TT1Model


def _default_encode(text: str, vocab_size: int) -> torch.Tensor:
    """Byte-level deterministic fallback encoder (safe for any vocab_size >= 256)."""
    raw = text.encode("utf-8", errors="replace")
    if len(raw) == 0:
        raw = b" "
    ids = [b % vocab_size for b in raw]
    return torch.tensor([ids], dtype=torch.long)


def _tensor_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(x) for x in obj)
    return 0


def _snapshot_bytes(snap: BrainSnapshot) -> int:
    nbytes = _tensor_bytes(snap.ema_token_loss) + _tensor_bytes(snap.fast_weights)
    if snap.stream_states is not None:
        for lp in snap.stream_states:
            for st in lp:
                nbytes += _tensor_bytes(st.conv_cache)
                fs = st.field_state
                if fs is not None:
                    for attr in ("pinned", "pinned_state", "region_states", "region_matrices", "shared_state", "prev_u_tail"):
                        nbytes += _tensor_bytes(getattr(fs, attr, None))
    return nbytes


@dataclass
class PersistentTaskSpec:
    goal: str
    system_prompt: str = "Verify every step before finishing; backtrack cleanly on stalls."
    max_steps: int = 32
    max_wall_seconds: float = 3600.0
    stall_patience: int = 2
    enable_task_plasticity: bool = True
    reset_fast_weights_on_exit: bool = True
    early_exit_entropy: float = 0.0


@dataclass
class MilestoneNode:
    step: int
    score: float
    note: str
    brain_snapshot: BrainSnapshot
    env_state: Any
    snapshot_bytes: int


@dataclass
class PersistentStepRecord:
    step: int
    action_summary: str
    score: float
    passed: bool
    obs_skipped_frac: float
    rolled_back: bool
    rollback_ms: float
    state_bytes: int
    steered: bool


@dataclass
class PersistentResult:
    passed: bool
    best_score: float
    steps_run: int
    rollbacks: int
    steerings_applied: int
    wall_seconds: float
    peak_snapshot_bytes: int
    final_env_state: Any
    lessons: List[str]
    archive_pages: int
    trajectory: List[PersistentStepRecord] = field(default_factory=list)


class PersistentRunner:
    """Long-horizon Plan -> Act -> Verify -> Stall-Detect -> Rollback runner for tt-1-Base."""

    def __init__(
        self,
        model: TT1Model,
        encode_fn: Optional[Callable[[str], torch.Tensor]] = None,
        archive_chunk_chars: int = 320,
    ):
        self.model = model
        self.encode_fn = encode_fn or (lambda s: _default_encode(s, model.cfg.vocab_size))
        self.archive = EpisodicArchive(chunk_chars=archive_chunk_chars)
        self._steering_queue: Deque[str] = deque()

    def steer(self, instruction: str) -> None:
        """Queue a live mid-run course correction (injected into pinned GOAL slot without restart)."""
        self._steering_queue.append(instruction)

    @torch.no_grad()
    def _ingest_text(
        self,
        text: str,
        role: RoleID,
        stream_states: Optional[List[List[TT1BlockState]]],
        early_exit_entropy: float = 0.0,
    ) -> Tuple[List[List[TT1BlockState]], float, torch.Tensor]:
        device = next(self.model.parameters()).device
        ids = self.encode_fn(text).to(device)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        roles = torch.full_like(ids, int(role))
        out = self.model(
            ids,
            role_ids=roles,
            stream_states=stream_states,
            early_exit_entropy=early_exit_entropy,
            return_aux=True,
        )
        return out["stream_states"], float(out["obs_ffn_skipped_frac"]), out["logits"]

    def run(
        self,
        spec: PersistentTaskSpec,
        initial_env_state: Any,
        act_fn: Callable[[int, Any, TT1Model, List[List[TT1BlockState]], EpisodicArchive, List[str]], Tuple[str, Any]],
        verify_fn: Callable[[Any], Tuple[bool, float, str]],
    ) -> PersistentResult:
        """Execute an autonomous persistent workflow until verified, deadline, or max_steps."""
        t0 = time.time()
        was_training = self.model.training
        self.model.eval()

        # Start from a clean per-task private slate
        if spec.reset_fast_weights_on_exit:
            self.model.reset_fast_weights()

        stream_states: Optional[List[List[TT1BlockState]]] = None
        lessons: List[str] = []
        trajectory: List[PersistentStepRecord] = []
        rollbacks = 0
        steerings_applied = 0
        peak_snap_bytes = 0

        try:
            # 1. Pin immutable SYSTEM & GOAL constraints into non-decaying pinned state
            stream_states, _, _ = self._ingest_text(
                spec.system_prompt, RoleID.SYSTEM, stream_states, early_exit_entropy=spec.early_exit_entropy
            )
            stream_states, _, _ = self._ingest_text(
                spec.goal, RoleID.GOAL, stream_states, early_exit_entropy=spec.early_exit_entropy
            )
            self.archive.ingest_stream(f"[GOAL] {spec.goal}\n")

            env_state = copy.deepcopy(initial_env_state)
            init_passed, init_score, init_obs = verify_fn(env_state)
            init_snap = self.model.snapshot(stream_states)
            init_bytes = _snapshot_bytes(init_snap)
            peak_snap_bytes = max(peak_snap_bytes, init_bytes)

            best_milestone = MilestoneNode(
                step=0,
                score=init_score,
                note="initial_state",
                brain_snapshot=init_snap,
                env_state=copy.deepcopy(env_state),
                snapshot_bytes=init_bytes,
            )

            if init_passed:
                return PersistentResult(
                    passed=True,
                    best_score=init_score,
                    steps_run=0,
                    rollbacks=0,
                    steerings_applied=0,
                    wall_seconds=time.time() - t0,
                    peak_snapshot_bytes=peak_snap_bytes,
                    final_env_state=env_state,
                    lessons=lessons,
                    archive_pages=len(self.archive.pages),
                    trajectory=trajectory,
                )

            steps_since_improve = 0
            passed = False

            for step in range(1, spec.max_steps + 1):
                if (time.time() - t0) >= spec.max_wall_seconds:
                    break

                # Apply any live user steering instructions straight into pinned GOAL track!
                steered = False
                while self._steering_queue:
                    instr = self._steering_queue.popleft()
                    stream_states, _, _ = self._ingest_text(
                        f"[STEER] {instr}", RoleID.GOAL, stream_states, early_exit_entropy=spec.early_exit_entropy
                    )
                    self.archive.ingest_stream(f"[STEER @ step {step}] {instr}\n")
                    lessons.append(f"User steering: {instr}")
                    steerings_applied += 1
                    steered = True

                # 2. Think & Act (agent proposes next step & updates environment)
                action_text, candidate_env = act_fn(step, env_state, self.model, stream_states, self.archive, lessons)
                stream_states, _, _ = self._ingest_text(
                    action_text, RoleID.TOOL_CALL, stream_states, early_exit_entropy=spec.early_exit_entropy
                )

                # 3. Verify objectively in environment (archive full verbose output in 0-VRAM RAM)
                passed, score, obs_text = verify_fn(candidate_env)
                self.archive.ingest_stream(f"[STEP {step} OBS] {obs_text}\n")

                # Feed verifier logs via RoleID.TOOL_OBS -> Surprise MoD skips boring log noise + anti-poisoning lock!
                stream_states, obs_skip_frac, _ = self._ingest_text(
                    obs_text, RoleID.TOOL_OBS, stream_states, early_exit_entropy=spec.early_exit_entropy
                )

                env_state = candidate_env
                rolled_back = False
                rollback_ms = 0.0

                if score > best_milestone.score + 1e-9:
                    # Verified improvement -> commit new KB-scale milestone snapshot!
                    snap = self.model.snapshot(stream_states)
                    s_bytes = _snapshot_bytes(snap)
                    peak_snap_bytes = max(peak_snap_bytes, s_bytes)
                    best_milestone = MilestoneNode(
                        step=step,
                        score=score,
                        note=action_text[:120],
                        brain_snapshot=snap,
                        env_state=copy.deepcopy(env_state),
                        snapshot_bytes=s_bytes,
                    )
                    steps_since_improve = 0

                    # Optional task-local verified plasticity (auto-reset on task exit!)
                    if spec.enable_task_plasticity and len(action_text) >= 4:
                        ids = self.encode_fn(action_text).to(next(self.model.parameters()).device)
                        if ids.dim() == 1:
                            ids = ids.unsqueeze(0)
                        if ids.size(1) >= 2:
                            self.model.online_step_chunk(
                                ids[:, :-1],
                                ids[:, 1:],
                                role=RoleID.THOUGHT,
                                stream_states=stream_states,
                                practice_steps=1,
                            )
                else:
                    steps_since_improve += 1
                    if not passed and steps_since_improve >= spec.stall_patience:
                        # Stall detected -> zero-pollution sub-ms rollback to last clean milestone!
                        t_rb = time.perf_counter()
                        stream_states = self.model.rollback(best_milestone.brain_snapshot)
                        rollback_ms = (time.perf_counter() - t_rb) * 1000.0
                        env_state = copy.deepcopy(best_milestone.env_state)
                        rollbacks += 1
                        rolled_back = True
                        steps_since_improve = 0

                        lesson = f"Avoid dead end from step {step}: {action_text[:80]} (score={score:.3f})"
                        lessons.append(lesson)
                        # Inject compact failure lesson cleanly into post-rollback THOUGHT track
                        stream_states, _, _ = self._ingest_text(
                            lesson, RoleID.THOUGHT, stream_states, early_exit_entropy=spec.early_exit_entropy
                        )

                cur_snap_bytes = _snapshot_bytes(self.model.snapshot(stream_states))
                peak_snap_bytes = max(peak_snap_bytes, cur_snap_bytes)
                trajectory.append(
                    PersistentStepRecord(
                        step=step,
                        action_summary=action_text[:100],
                        score=score,
                        passed=passed,
                        obs_skipped_frac=obs_skip_frac,
                        rolled_back=rolled_back,
                        rollback_ms=rollback_ms,
                        state_bytes=cur_snap_bytes,
                        steered=steered,
                    )
                )

                if passed:
                    break

            return PersistentResult(
                passed=passed,
                best_score=best_milestone.score,
                steps_run=len(trajectory),
                rollbacks=rollbacks,
                steerings_applied=steerings_applied,
                wall_seconds=time.time() - t0,
                peak_snapshot_bytes=peak_snap_bytes,
                final_env_state=best_milestone.env_state if not passed else env_state,
                lessons=lessons,
                archive_pages=len(self.archive.pages),
                trajectory=trajectory,
            )
        finally:
            # Strict multi-tenant privacy guarantee: never leave task-local fast weights on shared backbone!
            if spec.reset_fast_weights_on_exit:
                self.model.reset_fast_weights()
            if was_training:
                self.model.train()
