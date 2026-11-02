"""Torch side of the NVARC stage: in-place LoRA, test-time training, DFS, rescoring.

LoRA is implemented directly (no peft/Unsloth) so the stage only needs torch and
transformers from our own offline runtime. Adapters are re-initialised per task.
"""
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .views import (INITIAL_ROW_STATE, MAX_OUTPUT_TOKENS, RowValidator, TokenMap, prompt,
                    scoring_views, task_seed, training_sample)

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha/rank
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.empty(base.out_features, rank, device=device, dtype=torch.float32))
        self.enabled = True
        self.reset()

    def reset(self):
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        a, b = self.lora_a.to(x.dtype), self.lora_b.to(x.dtype)
        return y + F.linear(F.linear(x, a), b)*self.scale


def attach_lora(model, rank, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    modules = []
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                child = getattr(parent, name, None)
                if isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, rank, alpha)
                    setattr(parent, name, wrapped)
                    modules.append(wrapped)
    if not modules:
        raise ValueError('No LoRA target layers found')
    return modules


def load(model_path, rank=256, alpha=32, device='cuda'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokens = TokenMap.from_tokenizer(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation='sdpa')
    model.to(device)
    model.config.use_cache = False
    lora = attach_lora(model, rank, alpha)
    return model, tokens, lora


def train(model, lora, tokens, task, key, settings, deadline, log):
    """Per-task fine-tune on augmented demonstrations; stops at `deadline`."""
    for module in lora:
        module.reset()
    params = [p for m in lora for p in (m.lora_a, m.lora_b)]
    optimizer = torch.optim.AdamW(params, lr=settings['lr'], betas=(.9, .999), weight_decay=0.)
    steps, warmup = settings['train_steps'], settings['warmup_steps']
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1., (s+1)/max(1, warmup)) *
                                                 .5*(1+math.cos(math.pi*min(1., s/max(1, steps)))))
    rng = random.Random(task_seed(key, 'train'))
    model.train()
    checkpointing = always_checkpoint = False
    done, losses = 0, []
    for step in range(steps):
        if time.time() >= deadline:
            break
        ids, mask = training_sample(tokens, task, rng, settings['max_train_tokens'])
        long = always_checkpoint or len(ids) > settings['checkpoint_above_tokens']
        if long != checkpointing:
            if long:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            else:
                model.gradient_checkpointing_disable()
            checkpointing = long
        x = torch.tensor([ids], device=model.device)
        labels = torch.tensor([[t if m else -100 for t, m in zip(ids, mask)]], device=model.device)
        try:
            loss = model(input_ids=x, labels=labels, use_cache=False).loss
            loss.backward()
        except torch.cuda.OutOfMemoryError:
            # Drop this sample and keep training with activations recomputed.
            loss = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if checkpointing:
                raise
            always_checkpoint = True
            log(f'{key}: OOM at {len(ids)} tokens; checkpointing from now on')
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        done += 1
    if checkpointing:
        model.gradient_checkpointing_disable()
    model.eval()
    del optimizer, schedule
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f'{key}: trained {done}/{steps} steps, final loss {sum(losses[-8:])/max(1, len(losses[-8:])):.4f}')
    return done


def _prefix_cache(model, ids):
    from transformers import DynamicCache
    cache = DynamicCache()
    out = model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache, use_cache=True)
    return cache, out.logits[0, -1].float().log_softmax(-1).cpu()


@torch.no_grad()
def dfs(model, tokens, ids, max_nll, max_calls, deadline):
    """All completions with cumulative NLL <= max_nll plus the greedy path, KV-cache cropping.

    The stack only ever holds children of nodes on the current path, so cropping
    the cache to the parent length always leaves a valid prefix.
    """
    validator = RowValidator(tokens)
    base = len(ids)
    cache, logp = _prefix_cache(model, ids)
    found = []
    stack = []

    def push(path, nll, state, logp, greedy):
        allowed = [(nll - float(logp[token]), token) for token in [*tokens.digit, tokens.newline, tokens.end]
                   if validator.allowed(state, token)]
        if not allowed:
            return
        best = min(allowed)
        options = [option for option in allowed if option[0] <= max_nll]
        if greedy and best not in options:
            options.append(best)
        # Lowest cost is explored first: push it last. Only the argmax child of
        # the greedy path stays greedy, so every view yields at least one grid.
        for cost, token in sorted(options, reverse=True):
            stack.append((path, cost, state, token, greedy and (cost, token) == best))

    push([], 0., INITIAL_ROW_STATE, logp, True)
    calls = 0
    while stack and calls < max_calls and time.time() < deadline:
        path, nll, state, token, greedy = stack.pop()
        if token == tokens.end:
            grid = tokens.decode(path)
            if grid is not None:
                found.append((grid, nll))
            continue
        if len(path) + 1 >= MAX_OUTPUT_TOKENS:
            continue
        cache.crop(base + len(path))
        out = model(input_ids=torch.tensor([[token]], device=model.device), past_key_values=cache, use_cache=True)
        calls += 1
        push(path + [token], nll, validator.step(state, token), out.logits[0, -1].float().log_softmax(-1).cpu(), greedy)
    del cache
    return found, calls


@torch.no_grad()
def sequence_nll(model, tokens, ids, grids):
    """Summed NLL of each grid (plus <|im_end|>) after the shared prompt `ids`."""
    cache, first = _prefix_cache(model, ids)
    base = len(ids)
    result = []
    for grid in grids:
        target = tokens.grid(grid) + [tokens.end]
        cache.crop(base)
        nll = -float(first[target[0]])
        if len(target) > 1:
            out = model(input_ids=torch.tensor([target[:-1]], device=model.device), past_key_values=cache, use_cache=True)
            logp = out.logits[0].float().log_softmax(-1)
            nll -= float(logp.gather(1, torch.tensor(target[1:], device=model.device)[:, None]).sum())
        result.append(nll)
    del cache
    return result


def solve_output(model, tokens, task, key, index, settings, deadline, log):
    """DFS under the 8 fixed views, then rescore every distinct grid under all 8."""
    views = scoring_views(key)
    discoveries = {}
    dfs_deadline = time.time() + settings['dfs_share']*max(0., deadline-time.time())
    for v, view in enumerate(views):
        if time.time() >= dfs_deadline:
            break
        ids, _ = prompt(tokens, task, index, view, settings['max_prompt_tokens'])
        # Each remaining view gets an equal slice of what is left.
        slice_end = time.time() + (dfs_deadline-time.time())/(len(views)-v)
        found, calls = dfs(model, tokens, ids, settings['max_nll'], settings['max_calls'], slice_end)
        for grid, _ in found:
            original = view.invert(grid)
            k = tuple(map(tuple, original))
            discoveries[k] = discoveries.get(k, 0) + 1
    if len(discoveries) > settings['max_candidates']:
        keep = sorted(discoveries, key=lambda k: -discoveries[k])[:settings['max_candidates']]
        discoveries = {k: discoveries[k] for k in keep}
    grids = [[list(r) for r in k] for k in discoveries]
    rows = [{'grid': g, 'view_nll': [], 'discoveries': discoveries[tuple(map(tuple, g))]} for g in grids]
    if not grids:
        return []
    for view in views:
        ids, _ = prompt(tokens, task, index, view, settings['max_prompt_tokens'])
        for row, nll in zip(rows, sequence_nll(model, tokens, ids, [view.apply(g) for g in grids])):
            row['view_nll'].append(max(0., nll))
    log(f'{key}_{index}: {len(rows)} candidates')
    return rows
