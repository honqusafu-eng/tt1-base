"""tt-1-Base (v0.8) Verification Suite:
  [VERIFY 1] Per-Iteration Progressive Loop Gates: Norm Stability, Smooth Loop Curriculum Transition, & Exact Gradients
  [VERIFY 2] Inference-Time Token-Level Entropy Early-Exit: Confident Tokens Skip Loops vs Uncertain Tokens Deepen
  [VERIFY 3] PersistentRunner (O(1) 24h-Style Autonomous Harness):
             Pinned GOAL + Live Mid-Run Steering + Dead-End Stall Detection + <1ms KB-Scale Rollback +
             TOOL_OBS Log-Skipping + Zero-VRAM Archiving + Multi-Tenant Privacy Fast-Weight Reset
  [VERIFY 4] Colab Trainer Loop Curriculum Smoke Test (1 loop -> 2 loops transition on synthetic memmap)
"""

import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tt1_base import (
    MuonAdamW,
    PersistentRunner,
    PersistentTaskSpec,
    RoleID,
    TT1Config,
    TT1Model,
)


def make_v08_cfg() -> TT1Config:
    return TT1Config(
        vocab_size=256,
        d_model=64,
        state_mode="block_sparse_3d",
        n_state_regions=4,
        top_k_state=2,
        delta_d_k=16,
        delta_d_v=16,
        delta_chunk_size=8,
        d_pinned=16,
        gate_rank=8,
        n_ffn_experts=4,
        top_k_ffn=2,
        d_ffn_shared=48,
        d_ffn_expert=32,
        n_core_layers=2,
        n_loops=3,
        n_loops_thought=3,
        n_loops_action=1,
        max_loops=4,
        use_loop_gates=True,
        fast_rank=4,
        use_fast_weights=True,
        use_mtp=True,
    )


# =====================================================================
# VERIFY 1: Per-Iteration Progressive Loop Gates & Smooth Loop Unlock
# =====================================================================
def verify_progressive_loop_gates() -> None:
    print("=" * 78)
    print("[VERIFY 1] Progressive Loop Gates: Smooth Loop Curriculum & Exact Gradients")
    print("=" * 78)
    torch.manual_seed(42)

    cfg_gated = make_v08_cfg()
    m_gated = TT1Model(cfg_gated)

    cfg_raw = make_v08_cfg()
    cfg_raw.use_loop_gates = False
    m_raw = TT1Model(cfg_raw)
    # Copy shared parameters for fair apples-to-apples comparison
    m_raw.load_state_dict({k: v for k, v in m_gated.state_dict().items() if "loop_step_gates" not in k})

    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))

    # 1. Measure activation jump when transitioning 1 loop -> 3 loops (Loop Curriculum unlock!)
    m_gated.eval()
    m_raw.eval()
    with torch.no_grad():
        out_g1 = m_gated(x, targets=y, n_loops=1, return_aux=True)
        out_g3 = m_gated(x, targets=y, n_loops=3, return_aux=True)
        out_r1 = m_raw(x, targets=y, n_loops=1, return_aux=True)
        out_r3 = m_raw(x, targets=y, n_loops=3, return_aux=True)

    delta_gated = (out_g3["logits"] - out_g1["logits"]).abs().mean().item()
    delta_raw = (out_r3["logits"] - out_r1["logits"]).abs().mean().item()
    gates = out_g3["loop_gate_means"]
    print(f"  Initial Loop Gates (L1..L3)      : {[round(g, 3) for g in gates]}")
    print(f"  Logit Shock on 1->3 Loop Unlock  : Gated={delta_gated:.4f} vs Un-gated={delta_raw:.4f} ({delta_raw/max(delta_gated,1e-6):.2f}x smoother!)")
    assert delta_gated < delta_raw, "Progressive gates should reduce transition shock when unlocking loops!"
    assert gates[0] > 0.80 and gates[1] < 0.25, f"Unexpected initial progressive gate schedule: {gates}"

    # 2. Verify every loop gate receives non-zero exact backward gradients during training!
    m_gated.train()
    opt = MuonAdamW(m_gated, lr_muon=0.02, lr_adam=3e-3, exclude_param_ids={id(p) for p in m_gated.fast_parameters()})
    opt.zero_grad()
    _, loss = m_gated(x, targets=y, n_loops=3)
    loss.backward()
    gate_grad_norms = [float(g.weight.grad.norm().item() + g.bias.grad.norm().item()) for g in m_gated.loop_step_gates[:3]]
    print(f"  Loop Gate Grad Norms (L1..L3)    : {[round(v, 5) for v in gate_grad_norms]}")
    assert all(gn > 0.0 for gn in gate_grad_norms), f"Dead gradient in loop_step_gates: {gate_grad_norms}"
    opt.step()
    print("  [PASS] Progressive loop gates stabilize curriculum unlock & backprop cleanly!")


# =====================================================================
# VERIFY 2: Token-Level Entropy Early-Exit (Adaptive Depth!)
# =====================================================================
def verify_entropy_early_exit() -> None:
    print("\n" + "=" * 78)
    print("[VERIFY 2] Adaptive Token-Level Entropy Early-Exit (Confident vs Uncertain)")
    print("=" * 78)
    torch.manual_seed(7)
    cfg = make_v08_cfg()
    model = TT1Model(cfg)

    # Train briefly on a mixed corpus:
    # - Easy predictable pattern: [10, 20, 30, 40] repeating (near-0 entropy!)
    # - Hard ambiguous stream: uniform random tokens in [60, 250) (high calibrated entropy ~4.5+ nats!)
    easy_seq = torch.tensor([[10, 20, 30, 40] * 16], dtype=torch.long)  # (1, 64)
    opt = torch.optim.AdamW(model.slow_parameters(), lr=8e-3)
    model.train()
    for _ in range(50):
        opt.zero_grad()
        rand_batch = torch.randint(60, 250, (1, 64), dtype=torch.long)
        batch = torch.cat([easy_seq, rand_batch], dim=0)
        _, loss = model(batch[:, :-1], targets=batch[:, 1:], n_loops=1)
        loss.backward()
        opt.step()

    model.eval()
    hard_seq = torch.randint(60, 250, (1, 16), dtype=torch.long)

    # Single-token streaming decode comparison (where real wall-clock FLOPs are saved!)
    ee_thresh = 1.5  # nats (easy repeating token < 0.3 nats; ambiguous random token > 3.5 nats)
    with torch.no_grad():
        # Warm up state on easy prefix
        st_easy = model(easy_seq[:, :32], n_loops=3, return_aux=True)["stream_states"]
        easy_loops_executed = []
        for t in range(32, 48):
            out = model(
                easy_seq[:, t : t + 1],
                n_loops=3,
                stream_states=st_easy,
                early_exit_entropy=ee_thresh,
                return_aux=True,
            )
            st_easy = out["stream_states"]
            easy_loops_executed.append(out["loops_used"])

        st_hard = None
        hard_loops_executed = []
        for t in range(16):
            out = model(
                hard_seq[:, t : t + 1],
                n_loops=3,
                stream_states=st_hard,
                early_exit_entropy=ee_thresh,
                return_aux=True,
            )
            st_hard = out["stream_states"]
            hard_loops_executed.append(out["loops_used"])

    avg_easy = sum(easy_loops_executed) / len(easy_loops_executed)
    avg_hard = sum(hard_loops_executed) / len(hard_loops_executed)
    print(f"  Easy Confident Stream (thresh={ee_thresh}) : avg loops executed = {avg_easy:.2f} / 3.00 (per-step: {easy_loops_executed[:8]}...)")
    print(f"  Hard Uncertain Stream (thresh={ee_thresh}) : avg loops executed = {avg_hard:.2f} / 3.00 (per-step: {hard_loops_executed[:8]}...)")
    assert avg_easy < 1.5, f"Expected confident tokens to early-exit at Loop 1, got avg {avg_easy:.2f}"
    assert avg_hard > 2.5, f"Expected uncertain tokens to deepen to Loop 3, got avg {avg_hard:.2f}"
    print("  [PASS] Confident tokens physically skipped Loops 2-3; uncertain tokens deepened automatically!")


# =====================================================================
# VERIFY 3: PersistentRunner (O(1) Persistent Harness + Stall Rollback)
# =====================================================================
def verify_persistent_runner() -> None:
    print("\n" + "=" * 78)
    print("[VERIFY 3] PersistentRunner: O(1) State, Stall Rollback, Live Steering & Privacy")
    print("=" * 78)
    torch.manual_seed(123)
    cfg = make_v08_cfg()
    model = TT1Model(cfg)
    runner = PersistentRunner(model)

    # Synthetic multi-step coding/optimization sandbox:
    # - Starts at config={"mode": "baseline", "cache": False, "fix": False, "steered_opt": False}
    # - Step 1: enables cache (verified progress -> Milestone #1!)
    # - Step 2 & 3: agent falls into a dead-end refactor that breaks score -> Stall detected -> AUTO ROLLBACK to Milestone #1!
    # - Right before Step 4: user injects live mid-run steering ("must enable steered_opt")!
    # - Step 4 & 5: agent sees rollback lesson + live steering, skips dead-end, applies real fix + steered_opt -> PASSES!
    def verify_fn(env):
        score = 0.0
        notes = []
        if env.get("cache"):
            score += 0.35
            notes.append("cache=OK")
        if env.get("dead_end_bug"):
            score -= 0.50
            notes.append("ERROR: deadlock introduced by dead_end_bug! " + ("trace line ok; " * 25))
        if env.get("fix") and not env.get("dead_end_bug"):
            score += 0.40
            notes.append("core_fix=OK")
        if env.get("steered_opt") and not env.get("dead_end_bug"):
            score += 0.25
            notes.append("steered_opt=OK")
        passed = (score >= 0.99)
        obs = f"VERIFIER score={score:.2f} passed={passed} | " + " | ".join(notes) + (" | verbose_build_log_ok" * 12)
        return passed, score, obs

    def act_fn(step, env, _model, _states, archive, lessons):
        nxt = dict(env)
        if step == 1:
            nxt["cache"] = True
            return "ACTION: enable zero-copy cache module", nxt
        elif step == 2:
            nxt["dead_end_bug"] = True
            return "ACTION: try risky lock-free rewrite (dead-end branch A)", nxt
        elif step == 3:
            # Still stuck in broken branch -> triggers stall_patience=2 rollback!
            # Also schedule live user steering for step 4!
            runner.steer("Requirement update: also enable steered_opt before finishing.")
            return "ACTION: patch risky rewrite (still broken branch A)", nxt
        elif step == 4:
            # After rollback, env["dead_end_bug"] must have been rewound to False!
            assert not env.get("dead_end_bug", False), "Rollback failed to rewind dead_end_bug!"
            assert any("Avoid dead end" in l for l in lessons), "Rollback failed to record failure lesson!"
            nxt["fix"] = True
            return "ACTION: apply clean surgical core_fix after rollback", nxt
        else:
            # Verify archive lookup still works with 0 GPU VRAM
            hits = archive.flip_book("steered_opt", top_k=1)
            assert len(hits) == 1, "EpisodicArchive failed to retrieve live steering record!"
            nxt["steered_opt"] = True
            return "ACTION: enable steered_opt per live user steering", nxt

    spec = PersistentTaskSpec(
        goal="Optimize service module until all verification checks pass.",
        max_steps=10,
        stall_patience=2,
        enable_task_plasticity=True,
        reset_fast_weights_on_exit=True,
        early_exit_entropy=0.0,
    )
    init_env = {"cache": False, "dead_end_bug": False, "fix": False, "steered_opt": False}
    user_b_probe = torch.randint(0, 256, (1, 16))
    model.eval()
    with torch.no_grad():
        user_b_before, _ = model(user_b_probe)

    res = runner.run(spec, init_env, act_fn, verify_fn)

    with torch.no_grad():
        user_b_after, _ = model(user_b_probe)

    state_sizes = [r.state_bytes for r in res.trajectory]
    rb_latencies = [r.rollback_ms for r in res.trajectory if r.rolled_back]
    avg_obs_skip = sum(r.obs_skipped_frac for r in res.trajectory) / len(res.trajectory)
    fast_b_max = max(float(m.B.data.abs().max().item()) for m in model.modules() if hasattr(m, "A") and hasattr(m, "B"))
    user_b_diff = float((user_b_after - user_b_before).abs().max().item())

    print(f"  Passed Goal              : {res.passed} | Best Score = {res.best_score:.2f} | Steps = {res.steps_run}")
    print(f"  Auto Rollbacks Triggered : {res.rollbacks} | Rollback Latency = {rb_latencies[0]:.3f} ms")
    print(f"  Live User Steerings      : {res.steerings_applied}")
    print(f"  O(1) State Bytes / Step  : {state_sizes} (min={min(state_sizes)/1024:.1f} KB, max={max(state_sizes)/1024:.1f} KB)")
    print(f"  Avg TOOL_OBS MoD Skipped : {avg_obs_skip*100:.1f}% | 0-VRAM Archive Pages = {res.archive_pages}")
    print(f"  Multi-Tenant Zero-Leak   : PlasticAdapter.B max={fast_b_max:.2e} | User-B Logit Diff={user_b_diff:.2e}")

    assert res.passed, f"PersistentRunner did not pass task! {res}"
    assert res.rollbacks == 1, f"Expected 1 stall-triggered rollback, got {res.rollbacks}"
    assert res.steerings_applied == 1, f"Expected 1 live user steering, got {res.steerings_applied}"
    # Strictly O(1) bounded regardless of trajectory length (lazy region_states[m] allocate once on first visit)
    assert max(state_sizes) <= 80 * 1024 and (max(state_sizes) - min(state_sizes)) <= 4096, (
        f"State bytes exceeded O(1) constant ceiling! {state_sizes}"
    )
    assert avg_obs_skip >= 0.45, f"Expected ~50% TOOL_OBS skip, got {avg_obs_skip}"
    assert fast_b_max == 0.0 and user_b_diff == 0.0, f"Cross-tenant privacy leak detected! B={fast_b_max}, diff={user_b_diff}"
    print("  [PASS] PersistentRunner verified end-to-end with strictly constant O(1) state & 0.00e+00 privacy leak!")


# =====================================================================
# VERIFY 4: Colab Trainer Loop Curriculum Smoke Test
# =====================================================================
def verify_colab_loop_curriculum() -> None:
    print("\n" + "=" * 78)
    print("[VERIFY 4] Colab Trainer Loop Curriculum End-to-End Smoke Test (1 -> 2 Loops)")
    print("=" * 78)
    sys.path.insert(0, "/home/antigravity/tt1_base/colab")
    import train_tt1_colab as tc

    with tempfile.TemporaryDirectory() as tmpdir:
        rng = np.random.default_rng(0)
        train_arr = rng.integers(0, 256, size=4096, dtype=np.uint16)
        val_arr = rng.integers(0, 256, size=2048, dtype=np.uint16)
        t_path = os.path.join(tmpdir, "t.bin")
        v_path = os.path.join(tmpdir, "v.bin")
        train_arr.tofile(t_path)
        val_arr.tofile(v_path)
        t_mm = np.memmap(t_path, dtype=np.uint16, mode="r")
        v_mm = np.memmap(v_path, dtype=np.uint16, mode="r")

        cfg = make_v08_cfg()
        cfg.n_loops = 2
        model = TT1Model(cfg)

        class Args:
            lr_muon = 0.015
            lr_adam = 3e-3
            enable_growth = False
            resume = False
            steps = 6
            eval_every = 3
            max_minutes = 0.0
            loop_curriculum_frac = 0.5  # Steps 1..3 run 1 loop; Steps 4..6 unlock 2 loops!
            save_dir = tmpdir

        p = {"seq_len": 32, "micro_batch": 2, "grad_accum": 1, "total_steps": 6}
        res = tc.train_one_model("smoke_tt1_v08", model, t_mm, v_mm, p, Args(), torch.device("cpu"), torch.float32)
        loop_hist = [(h["step"], h["loops"]) for h in res["history"]]
        print(f"  Recorded (step, loops)   : {loop_hist}")
        assert any(s <= 3 and l == 1 for s, l in loop_hist), f"Expected 1 loop in first half: {loop_hist}"
        assert any(s >= 4 and l == 2 for s, l in loop_hist), f"Expected 2 loops in second half: {loop_hist}"
        print("  [PASS] Colab Loop Curriculum smoothly switched 1 -> 2 loops and saved checkpoints!")


if __name__ == "__main__":
    verify_progressive_loop_gates()
    verify_entropy_early_exit()
    verify_persistent_runner()
    verify_colab_loop_curriculum()
    print("\n" + "=" * 78)
    print("ALL v0.8 VERIFICATION CHECKS PASSED!")
    print("=" * 78)
