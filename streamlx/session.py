"""Shared session loading and chunked prefill helpers for `serve` and `generate`."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import mlx.core as mx

from .integrate import load_streaming_model, prefill_cache
from .pipeline_adapters import (
    adapter_for,
    default_draft,
    greedy,
    headless_adapter,
    load_drafter,
)

# Each chunk's expert sweep reads ~every expert once, so prefill bytes scale
# ~1/chunk. 4096 halves 2048's reads for modest peak memory.
PREFILL_STEP = 4096


def _close_all(*objs) -> None:
    """Call idempotent .close() on each object, ignoring missing methods."""
    for obj in objs:
        fn = getattr(obj, "close", None)
        if callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001 — never mask an earlier load error
                pass


@dataclass
class StreamingSession:
    """Loaded streaming trunk, expert pools, reader, and optional drafter/adapter."""

    model: object
    tokenizer: object
    pools: dict
    reader: object
    drafter: object
    adapter: object
    draft_k: int

    def close(self) -> None:
        """Release adapter/drafter/model/reader executors and file descriptors."""
        _close_all(self.adapter, self.drafter, self.model, self.reader)


def load_session(model_dir: str, initial_budget_bytes: int, *,
                 draft_head: str = "auto", draft_k: int | None = None,
                 trust_remote_code: bool = False,
                 tokenizer_config: dict | None = None,
                 log_prefix: str = "[streamlx]") -> StreamingSession:
    """Load the streaming trunk, optional draft head, and pipeline adapter."""
    t0 = time.time()
    model, tokenizer, pools, reader = load_streaming_model(
        str(model_dir), initial_budget_bytes,
        trust_remote_code=trust_remote_code,
        tokenizer_config=tokenizer_config)
    print(f"{log_prefix} trunk loaded in {time.time() - t0:.1f}s; "
          f"{len(pools)} pools", file=sys.stderr)

    drafter = ad = None
    try:
        head, k = default_draft(model_dir, draft_head, draft_k)
        if head:
            t0 = time.time()
            try:
                drafter = load_drafter(head, model, reader)
            except Exception as e:
                if draft_head != "auto":   # one that was asked for
                    raise
                print(f"{log_prefix} the checkpoint's draft head did not load "
                      f"({type(e).__name__}: {e}): decoding without it",
                      file=sys.stderr)

        if drafter is not None:
            ad = adapter_for(model, drafter)
            print(f"{log_prefix} draft head in {time.time() - t0:.1f}s, up to "
                  f"{k} tokens " + ("a forward" if getattr(ad, "batched", 0)
                                    else "in flight"), file=sys.stderr)
        elif draft_head == "auto":    # none, or one that did not load
            k = 0
            ad = headless_adapter(model, pools)    # drafts by copy alone
        else:
            k = 0

        return StreamingSession(model=model, tokenizer=tokenizer, pools=pools,
                                reader=reader, drafter=drafter, adapter=ad,
                                draft_k=k)
    except BaseException:
        _close_all(ad, drafter, model, reader)
        raise


def prefill_prompt(model, cache, prompt: list[int], sizes: list[int], *,
                   adapter=None, eval_last: bool = False,
                   before_eval=None, after_chunk=None):
    """Prefill `sum(sizes)` tokens of `prompt` in chunks under `prefill_cache`.

    Evaluates `[c.state for c in cache]` and any tap rows per chunk, primes
    `adapter` per chunk (without holding earlier chunks' tap rows in RAM), and
    clears the MLX buffer cache between chunks.

    - `before_eval(cache)`: optional hook run before `mx.eval` (e.g. KV
      quantization).
    - `after_chunk(done, n, later) -> list[int] | None`: optional hook run
      after each chunk; returning a `list` replaces the remaining chunk sizes.
    - `eval_last=True`: folds `greedy(logits[0, -1])` into the final chunk's
      eval. Returns `(done, first_tok, last_hidden)` where `last_hidden` is
      populated whenever the final chunk reaches the end of `prompt` (leaving
      an unpaired final hidden row).
    """
    remaining = list(sizes)
    if not remaining:
        return 0, None, None
    if any(n <= 0 for n in remaining) or sum(remaining) > len(prompt):
        raise ValueError(f"invalid chunk sizes {remaining} for prompt of length {len(prompt)}")
    tokens = mx.array(prompt)
    done = 0
    first_tok = None
    last_hidden = None
    while remaining:
        n, remaining = remaining[0], remaining[1:]
        is_last = not remaining
        chunk = tokens[None, done:done + n]
        with prefill_cache(cache):
            if adapter is None:
                logits = model(chunk, cache=cache)
                rows = None
            else:
                logits, rows = adapter.forward_taps(chunk, cache)
        if before_eval is not None:
            before_eval(cache)
        tok_mx = (greedy(logits[0, -1])
                  if (eval_last and (is_last or after_chunk is not None))
                  else None)
        eval_items = [[c.state for c in cache]]
        if rows is not None:
            eval_items.append(rows)
        if tok_mx is not None:
            eval_items.append(tok_mx)
        mx.eval(*eval_items)
        if tok_mx is not None:
            first_tok = int(tok_mx.item())
        if rows is not None and adapter is not None:
            # Prime only complete (hidden_i, next_token_i) pairs; if this
            # chunk reaches the end of `prompt`, keep the unpaired final row
            # as `last_hidden` instead of passing mismatched lengths.
            n_rows = int(rows.shape[1])
            nxt = prompt[done + 1:done + n_rows + 1]
            paired = len(nxt)
            if paired:
                adapter.prime_pairs(
                    rows if paired == n_rows else rows[:, :paired],
                    mx.array([nxt], dtype=mx.int32))
            if paired < n_rows:
                if n_rows > 1:
                    last_hidden = mx.array(rows[:, -1:])
                    mx.eval(last_hidden)
                else:
                    last_hidden = rows
        done += n
        del logits, rows, tok_mx, eval_items
        if remaining or n > 1:
            mx.clear_cache()
        if after_chunk is not None:
            updated = after_chunk(done, n, remaining)
            if isinstance(updated, list):
                if any(m <= 0 for m in updated) or done + sum(updated) > len(prompt):
                    raise ValueError(
                        f"invalid updated chunk sizes {updated} at done={done} "
                        f"for prompt of length {len(prompt)}")
                remaining = list(updated)
    return done, first_tok, last_hidden
