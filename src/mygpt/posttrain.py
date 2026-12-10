"""Post-training: SFT, DPO, reward models, GRPO/RL and context extension."""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import re
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import paths
from .checkpoints import load_checkpoint, resolve_base, save_stage
from .config import GPTConfig, param_count
from .console import say
from .data import (
    build_sft_stream,
    collate,
    completion_len,
    full_seq,
    get_batch,
    get_sft_batch,
    load_corpus,
    load_pairs,
    load_prefs,
    pad_batch,
    pair_seq,
    sft_loss_on,
    tokenize_text,
)
from .hardware import configure_torch, hw_profile, infer_bytes
from .model import GPT
from .tokenizers import CharTokenizer, safe_encode, tok_from_state


def _arg(args, name, default=None):
    return getattr(args, name, default)


def _amp_dtype(device: str):
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=_amp_dtype(device))
    return nullcontext()


def _scaler(device: str):
    enabled = device.startswith("cuda") and _amp_dtype(device) == torch.float16
    return torch.amp.GradScaler("cuda", enabled=enabled)


def token_logps(model: GPT, x: torch.Tensor, y: torch.Tensor):
    logits, _ = model(x)
    logp = F.log_softmax(logits.float(), dim=-1).gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = (y != -100).float()
    return logp * mask, mask


# ---------------------------------------------------------------------------
# SFT
# ---------------------------------------------------------------------------


def run_sft(args) -> str:
    torch.manual_seed(int(_arg(args, "seed", 42)))
    np.random.seed(int(_arg(args, "seed", 42)))
    hw = hw_profile(_arg(args, "device", None))
    dev = hw["device"]
    configure_torch(dev)
    path = resolve_base(_arg(args, "base", None), hw)
    model, tok, meta, cfg = load_checkpoint(path, dev, eval_mode=False)
    pairs = load_pairs(args.data)
    if not pairs:
        raise SystemExit(
            f"{args.data}: no (prompt, response) pairs — use JSONL {{'prompt','response'}} "
            "or Q:/A: blocks"
        )
    hold = pairs[-max(1, len(pairs) // 10) :] if len(pairs) >= 20 else []
    train_pairs = pairs[: len(pairs) - len(hold)] if hold else pairs
    ids, mask = build_sft_stream(train_pairs, tok)
    say(f"SFT: {len(pairs)} pairs (holdout {len(hold)}) | base {path} ({meta.get('stage', 'pretrain')})")

    opt = _make_opt(model, float(_arg(args, "lr", 3e-4)), int(_arg(args, "steps", 200)))
    sched = _make_sched(opt, int(_arg(args, "steps", 200)), 10)
    block = min(cfg.block_size, 256)
    scaler = _scaler(dev)
    ctx = _autocast(dev)
    model.train()

    steps = int(_arg(args, "steps", 200))
    batch = int(_arg(args, "batch_size", 16))
    for step in range(steps):
        x, y = get_sft_batch(ids, mask, block, batch)
        x, y = x.to(dev), y.to(dev)
        with ctx:
            loss = model(x, y)[1]
            if loss is None:
                raise RuntimeError("SFT loss is None")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            say(f"sft step {step:4d} | loss {loss.item():.4f}")

    extra = {}
    if hold:
        hi, hm = build_sft_stream(hold, tok)
        if len(hi) > 4:
            was_training = model.training
            model.eval()
            extra["val_loss"] = sft_loss_on(model, hi, hm, block, 8)
            if was_training:
                model.train()
            say(f"holdout (response tokens) loss {extra['val_loss']:.4f}")
    out = save_stage(
        model,
        tok,
        path,
        meta,
        "sft",
        extra,
        ckpt_dir=_arg(args, "ckpt_dir", None),
    )
    say(f"saved: {out}")
    return out


def _make_opt(model: nn.Module, lr: float, steps: int, wd: float = 0.0):
    from .train import make_optimizer

    return make_optimizer(model, lr, wd, next(model.parameters()).device.type)


def _make_sched(opt, steps: int, warmup: int):
    from .train import make_scheduler

    return make_scheduler(opt, steps, warmup)


# ---------------------------------------------------------------------------
# DPO
# ---------------------------------------------------------------------------


def dpo_loss(policy: GPT, ref: GPT, X, Y, beta: float):
    n = X.size(0) // 2
    seq = token_logps(policy, X, Y)[0].sum(-1)
    with torch.no_grad():
        rseq = token_logps(ref, X, Y)[0].sum(-1)
    margin = beta * ((seq[:n] - seq[n:]) - (rseq[:n] - rseq[n:]))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean().item()


def run_dpo(args) -> str:
    torch.manual_seed(int(_arg(args, "seed", 42)))
    np.random.seed(int(_arg(args, "seed", 42)))
    hw = hw_profile(_arg(args, "device", None))
    dev = hw["device"]
    configure_torch(dev)
    path = resolve_base(_arg(args, "base", None), hw)
    model, tok, meta, cfg = load_checkpoint(path, dev, eval_mode=False)
    prefs = load_prefs(args.prefs)
    beta = float(_arg(args, "beta", 0.1))
    if beta <= 0:
        raise SystemExit("--beta must be positive")

    ref = copy.deepcopy(model).eval()
    for param in ref.parameters():
        param.requires_grad_(False)
    model.train()

    steps = int(_arg(args, "steps", 100))
    batch = int(_arg(args, "batch_size", 8))
    opt = _make_opt(model, float(_arg(args, "lr", 2e-5)), steps)
    sched = _make_sched(opt, steps, 10)
    block = min(cfg.block_size, 256)
    say(f"DPO: {len(prefs)} pairs, beta {beta} | base {path}")

    acc = 0.0
    for step in range(steps):
        pick = [prefs[i] for i in np.random.randint(0, len(prefs), batch)]
        seqs = [pair_seq(tok, p, c, block) for p, c, _ in pick] + [
            pair_seq(tok, p, r, block) for p, _, r in pick
        ]
        X, Y = (t.to(dev) for t in collate(seqs))
        loss, acc = dpo_loss(model, ref, X, Y, beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps - 1:
            say(f"dpo step {step:4d} | loss {loss.item():.4f} | preference accuracy {acc:.2f}")

    out = save_stage(
        model,
        tok,
        path,
        meta,
        "dpo",
        {"beta": beta, "pref_acc": acc},
        ckpt_dir=_arg(args, "ckpt_dir", None),
    )
    say(f"saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Reward model
# ---------------------------------------------------------------------------


class RewardModel(nn.Module):
    def __init__(self, gpt: GPT):
        super().__init__()
        self.gpt = gpt
        self.head = nn.Linear(gpt.config.n_embd, 1)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, X: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        features = self.gpt.features(X)
        return self.head(features[torch.arange(X.size(0), device=X.device), lens - 1]).squeeze(-1)


def rm_pair_loss(rm: RewardModel, tok, batch, block: int, device: str = "cpu"):
    X, L = pad_batch(
        [full_seq(tok, p, c, block) for p, c, _ in batch]
        + [full_seq(tok, p, r, block) for p, _, r in batch]
    )
    scores = rm(X.to(device), L.to(device))
    n = len(batch)
    return -F.logsigmoid(scores[:n] - scores[n:]).mean(), (scores[:n] > scores[n:]).float().mean().item()


def rm_score(rm: RewardModel, tok, prompt: str, response: str) -> float:
    dev = next(rm.parameters()).device
    X, L = pad_batch([full_seq(tok, prompt, response, rm.gpt.config.block_size)])
    with torch.no_grad():
        return float(rm(X.to(dev), L.to(dev)).item())


def run_rm(args) -> str:
    torch.manual_seed(int(_arg(args, "seed", 42)))
    np.random.seed(int(_arg(args, "seed", 42)))
    hw = hw_profile(_arg(args, "device", None))
    dev = hw["device"]
    configure_torch(dev)
    path = resolve_base(_arg(args, "base", None), hw)
    gpt, tok, meta, cfg = load_checkpoint(path, dev, eval_mode=False)
    rm = RewardModel(gpt).to(dev).train()
    prefs = load_prefs(args.prefs)
    steps = int(_arg(args, "steps", 200))
    batch = int(_arg(args, "batch_size", 8))
    opt = _make_opt(rm, float(_arg(args, "lr", 1e-4)), steps)
    sched = _make_sched(opt, steps, 10)
    block = min(cfg.block_size, 256)
    say(f"reward model: {len(prefs)} pairs | base {path}")

    acc = 0.0
    for step in range(steps):
        batch_rows = [prefs[i] for i in np.random.randint(0, len(prefs), batch)]
        loss, acc = rm_pair_loss(rm, tok, batch_rows, block, dev)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps - 1:
            say(f"rm step {step:4d} | loss {loss.item():.4f} | ranking accuracy {acc:.2f}")

    os.makedirs(paths.RM_DIR, exist_ok=True)
    out = os.path.join(paths.RM_DIR, f"rm-{os.path.splitext(os.path.basename(path))[0]}.pt")
    tmp = out + ".tmp"
    torch.save(
        {
            "gpt": gpt.state_dict(),
            "head": rm.head.state_dict(),
            "config": cfg.to_dict(),
            "tokenizer": tok.state(),
            "meta": {"acc": acc, "base": path, "stage": "rm"},
        },
        tmp,
    )
    os.replace(tmp, out)
    say(f"saved: {out} (use with rl --reward rm:{out})")
    return out


def load_reward(path: str, device: str = "cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    gpt = GPT(GPTConfig.from_dict(ck["config"]))
    gpt.load_state_dict(ck["gpt"])
    rm = RewardModel(gpt)
    rm.head.load_state_dict(ck["head"])
    return rm.to(device).eval(), tok_from_state(ck["tokenizer"])


# ---------------------------------------------------------------------------
# GRPO / RL
# ---------------------------------------------------------------------------


def grpo(
    policy: GPT,
    ref: GPT,
    tok,
    prompts: list[str],
    reward_fn,
    steps: int,
    group: int = 8,
    per_step: int = 4,
    max_new: int = 48,
    lr: float = 1e-5,
    beta: float = 0.02,
    clip: float = 0.2,
    epochs: int = 1,
    device: str = "cpu",
    log=None,
) -> list[float]:
    if steps <= 0:
        return []
    if group < 2:
        raise ValueError("GRPO needs group >= 2")
    policy.eval()
    opt = _make_opt(policy, lr, steps)
    sched = _make_sched(opt, steps, max(1, steps // 10))
    block = policy.config.block_size
    history: list[float] = []

    for step in range(steps):
        rewards_all: list[float] = []
        kls: list[float] = []
        updated = False

        for prompt in [prompts[i] for i in np.random.randint(0, len(prompts), per_step)]:
            p_ids = safe_encode(tok, f"Q: {prompt}\nA: ")[0][-(block // 2) :]
            if not p_ids:
                continue
            P = len(p_ids)
            room = block - P
            if room < 2:
                continue
            full = policy.generate(
                torch.tensor([p_ids] * group, device=device),
                min(max_new, room - 1),
                temperature=1.0,
            )
            lens, rewards = [], []
            for row in full[:, P:].tolist():
                n, text = completion_len(tok, row)
                lens.append(n)
                rewards.append(float(reward_fn(prompt, text)))
            rewards_all.extend(rewards)

            r = torch.tensor(rewards, device=device, dtype=torch.float32)
            if r.numel() < 2 or float(r.std(unbiased=False)) < 1e-6:
                continue
            adv = ((r - r.mean()) / (r.std(unbiased=False) + 1e-4)).unsqueeze(1)

            x, y = full[:, :-1], full[:, 1:].clone()
            y[:, : P - 1] = -100
            for g in range(group):
                y[g, P - 1 + lens[g] :] = -100
            with torch.no_grad():
                old, mask = token_logps(policy, x, y)
                ref_lp, _ = token_logps(ref, x, y)

            for _ in range(max(1, epochs)):
                new, _ = token_logps(policy, x, y)
                ratio = (new - old).exp()
                surrogate = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
                diff = (ref_lp - new).clamp(min=-10.0, max=10.0)
                kl = diff.exp() - diff - 1
                loss = (-(surrogate - beta * kl) * mask).sum(-1) / mask.sum(-1).clamp(min=1)
                opt.zero_grad(set_to_none=True)
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                updated = True
            with torch.no_grad():
                kls.append(float(((kl * mask).sum() / mask.sum().clamp(min=1))))

        if updated:
            sched.step()
        history.append(float(np.mean(rewards_all)) if rewards_all else 0.0)
        if log and (step % 5 == 0 or step == steps - 1):
            log(
                f"rl step {step:3d} | mean reward {history[-1]:.3f} "
                f"| KL {np.mean(kls) if kls else 0:.4f}"
            )
    return history


def make_reward(spec: str, device: str = "cpu"):
    kind, _, arg = spec.partition(":")
    if kind == "match":
        try:
            pattern = re.compile(arg)
        except re.error as exc:
            raise SystemExit(f"invalid --reward regex: {exc}") from exc

        def reward(_prompt: str, response: str) -> float:
            return 1.0 if pattern.search(response) else 0.0

        return reward
    if kind == "chars":
        chars = set(arg)

        def reward(_prompt: str, response: str) -> float:
            return sum(c in chars for c in response) / max(len(response), 1)

        return reward
    if kind == "rm":
        rm, rtok = load_reward(arg, device)
        return lambda p, r: rm_score(rm, rtok, p, r)
    raise SystemExit(f"unknown reward: {spec} (use match:<regex>, chars:<set>, or rm:<path>)")


def run_rl(args) -> str:
    torch.manual_seed(int(_arg(args, "seed", 42)))
    np.random.seed(int(_arg(args, "seed", 42)))
    hw = hw_profile(_arg(args, "device", None))
    dev = hw["device"]
    configure_torch(dev)
    path = resolve_base(_arg(args, "base", None), hw)
    model, tok, meta, cfg = load_checkpoint(path, dev, eval_mode=False)

    prompts = []
    with open(args.prompts, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = re.sub(r"^\s*Q:\s*", "", line).strip()
            if line:
                prompts.append(line)
    if not prompts:
        raise SystemExit(f"{args.prompts}: no prompts (one per line)")

    ref = copy.deepcopy(model).eval()
    for param in ref.parameters():
        param.requires_grad_(False)

    say(
        f"GRPO: {len(prompts)} prompts, group {int(_arg(args, 'group', 8))}, "
        f"reward {args.reward} | base {path}"
    )
    hist = grpo(
        model,
        ref,
        tok,
        prompts,
        make_reward(args.reward, dev),
        int(_arg(args, "steps", 50)),
        int(_arg(args, "group", 8)),
        int(_arg(args, "per_step", 4)),
        int(_arg(args, "max_new", 48)),
        float(_arg(args, "lr", 1e-5)),
        float(_arg(args, "beta", 0.02)),
        device=dev,
        log=say,
    )
    if not hist:
        raise SystemExit("no GRPO steps were run")
    say(f"mean reward {hist[0]:.3f} -> {hist[-1]:.3f}")
    out = save_stage(
        model,
        tok,
        path,
        meta,
        "rl",
        {"reward": args.reward, "r0": hist[0], "r1": hist[-1]},
        ckpt_dir=_arg(args, "ckpt_dir", None),
    )
    say(f"saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Context extension and scaling experiment
# ---------------------------------------------------------------------------


def run_extend(args) -> str:
    hw = hw_profile(_arg(args, "device", None))
    path = resolve_base(_arg(args, "base", None), hw)
    model, tok, meta, cfg = load_checkpoint(path, hw["device"])
    if cfg.arch != "modern":
        raise SystemExit("GPT-2 uses learned position embeddings and cannot be extended; use a modern checkpoint")
    orig = cfg.rope_orig_ctx or cfg.block_size
    if args.ctx <= orig:
        raise SystemExit(f"--ctx must be greater than the training context ({orig})")
    cfg.rope_orig_ctx, cfg.rope_scale, cfg.block_size = orig, args.ctx / orig, args.ctx
    out = save_stage(
        model,
        tok,
        path,
        meta,
        meta.get("stage", "pretrain"),
        tag=f"ctx{args.ctx}",
        ckpt_dir=_arg(args, "ckpt_dir", None),
    )
    say(f"saved: {out} (x{cfg.rope_scale:.1f}, serving estimate {infer_bytes(cfg, hw) / 1e6:.0f} MB)")
    return out


def run_scale(args) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    text = load_corpus(args.data)
    tok = CharTokenizer(text)
    data = tokenize_text(tok, text)
    ladder = [(1, 64, 2), (2, 128, 4), (4, 256, 8)]
    rows = []
    started = time.time()
    for n_layer, n_embd, n_head in ladder:
        cfg = GPTConfig(
            vocab_size=tok.vocab_size,
            block_size=args.block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            dropout=0.0,
            arch="gpt2",
        )
        model = GPT(cfg)
        params = model.num_params()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        t0 = time.time()
        loss = None
        for _ in range(args.steps):
            x, y = get_batch(data, args.block_size, args.batch_size)
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        final_loss = float(loss.item()) if loss is not None else float("nan")
        rows.append([n_layer, n_embd, params, f"{final_loss:.4f}", f"{time.time() - t0:.1f}"])
        say(f"{n_layer} layers / d={n_embd}: {params / 1e6:.2f}M, loss {final_loss:.4f}, {time.time() - t0:.0f}s")

    with open("results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["n_layer", "n_embd", "params", "final_loss", "seconds"])
        writer.writerows(rows)
    say(f"saved: results.csv (total {time.time() - started:.0f}s)")
    say("interpretation: do more parameters lower loss at the same step count? does the small model plateau?")


__all__ = [
    "run_sft",
    "run_dpo",
    "run_rm",
    "run_rl",
    "run_extend",
    "run_scale",
    "grpo",
    "dpo_loss",
    "token_logps",
    "RewardModel",
    "rm_pair_loss",
    "rm_score",
    "load_reward",
    "make_reward",
]
