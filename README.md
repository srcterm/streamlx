# streamlx

**A lightweight SSD-streaming engine for mixture-of-experts models on Apple Silicon.** It serves MoE checkpoints several times larger than RAM to a coding agent, with the stock model's output: DeepSeek-V4.1 runs on a MacBook Air. The dense part of the model stays in RAM; the routed experts stay on the SSD and are read when a token needs them.

## Quick start

```sh
pip install git+https://github.com/srcterm/streamlx

streamlx serve /path/to/model
```

That is an OpenAI-compatible server on `http://localhost:8080/v1` for a coding agent or any client. The model is a local MLX checkpoint directory. On templates that support it, `--chat-template-args '{"enable_thinking": false}'` turns thinking off. On Mistral 5 Nano Preview it selects low reasoning effort. `streamlx generate /path/to/model --prompt "..."` runs one prompt and prints speed and memory figures.

## Features

![How streamlx serves a request](docs/pipeline.svg)

- **Pipelined expert fetching.** A checkpoint's MTP draft head puts several tokens in flight, staggered across each layer's routing boundary, so one token's expert reads hide behind the others' compute. Greedy output is unchanged, and a gate keeps plain decoding where that is faster ([paper](docs/pipelined-expert-fetching.pdf)).
- **Lookup drafts.** Where a reply repeats the conversation (a file written out again with an edit, a quoted function, a tool's output), the tokens that followed there are drafted and checked like a draft head's, with or without a head. Inkling-2-Mini writes a file from the prompt out again at 48 tok/s instead of 19.8.
- **Eviction by rank.** Where a layer's reads are slow enough to pay for it, a missed expert evicts the one the layer's router has ranked lowest lately, not the least recently used one. Inkling-2-Small reads 5.5% fewer bytes and decodes 6% faster.
- **Reads overlap compute.** A missed expert is read straight into its pool slot by parallel threads while the experts already in RAM run. Prefill reads each layer's experts once per chunk, the next layer's while this one computes.
- **Prompt cache on the SSD.** Prompts are stored as compressed segments shared across turns and conversations; a request restores its longest stored prefix and prefills only the rest.
- **Memory limit, on by default.** The pools shrink while a prompt chunk is prefilled and grow back for decoding, keeping MLX inside the GPU's working set.
- **Stock checkpoints.** StreamLX reads checkpoints in place and serves them through `mlx_lm.server`. For supported mlx-lm and mlx-vlm models it swaps the expert layer. [Mistral 5 Nano Preview](#mistral-5-nano-preview) uses StreamLX's own text model. Pipelined decoding needs a small adapter per architecture. About 12,100 lines of Python on `mlx`, `mlx-lm` and `mlx-vlm`, with no custom kernels.
- **Exact.** Output matches the stock model token for token: `streamlx validate` checks it on a model that fits in RAM, and the tests (`python -m unittest discover -s tests`) on toy checkpoints. Drafts checked in one forward are the exception (see Limits).

## Serving numbers

**M4 MacBook Air, 32 GB.** `streamlx serve <model>` with its defaults and thinking off, driven by a coding agent (pi): a cold first prompt of about 1,600 tokens, two or three requests per task. Checkpoints on a USB4 SSD (~3 GB/s peak).

| Model | Checkpoint | Pools | Prefill | Decode | Peak memory |
|---|---|---|---|---|---|
| Inkling-2-Mini, oQ4e | 16 GB | 12.8 GiB (all of it) | 210 tok/s | 21–23 tok/s | 16.2 GiB |
| Qwen3.8-Flash-Next, oQ4e | 99 GB | 16.4–18.2 GiB | 56 tok/s | 5.8–7.7 tok/s | 23.7 GiB |
| DeepSeek-V4.1-Flash, oQ2.5e | 343 GB | 8.9–10.7 GiB | 14 tok/s | 1.7–2.0 tok/s | 24.0 GiB |
| Inkling-2-Small, oQ2e | 181 GB | 13.3–15.1 GiB | 26 tok/s | 1.3–1.5 tok/s | 23.9 GiB |

A model larger than RAM is bound by the drive: more memory or a faster SSD means **more speed**. A model that fits is read into the pools at load and runs at mlx-lm's speed.

## Options

`streamlx serve` takes every `mlx_lm.server` flag (`--port`, `--host`, `--temp`, `--chat-template-args`, ...) plus:

| Flag | Default | |
|---|---|---|
| `--memory-gib` | 95% of the recommended GPU working set | MLX's memory limit, kept by resizing the pools; `0` turns it off |
| `--budget-gib` | what the memory limit leaves | the most RAM the expert pools take |
| `--draft-head`, `--draft-k` | the checkpoint's own head | pipelined decoding and its tokens in flight; `none` decodes plainly, without lookup drafts too |
| `--kv-cache-dir`, `--kv-cache-gib` | `~/.cache/streamlx/kv`, half of the free space and what the caches hold, up to 32 | prompt caches on the SSD and their disk limit, all models together |
| `--mlx-cache-gib` | 2 | GiB for MLX's freed buffers, or `auto` to size the cache per request |
| `--prefill-step-size` | 4096 | prefill chunk; larger chunks read fewer bytes per prompt |
| `--tokenizer-config`, `--trust-remote-code` | | passed to the tokenizer |

`--mlx-cache-gib auto` lowers MLX's buffer cache for a request when that saves a whole prefill pass of expert reads from the drive: of 2, 1.5, 1 and 0.5 GiB it takes the largest that gives the fewest chunks for the uncached history. It keeps 2 GiB otherwise, unless 2 GiB would not fit under `--memory-gib`, and always with `--memory-gib 0`. A long new prompt or tool output then reads the experts fewer times (DeepSeek-V4.1 on a 32 GB Mac: 1,850 new tokens in one pass instead of two, the first token after 130 s instead of 190). Different chunk boundaries round differently, so such a request can get different text, even with greedy decoding.

`STREAMLX_EVICT=lru` evicts the least recently used expert, `rank` ranks every layer (default `auto`); `STREAMLX_LOOKUP=0` turns off lookup drafts; `STREAMLX_KEEPALIVE=0` turns off the small GPU jobs that keep the GPU at speed while a decode waits on reads.

### Mistral 5 Nano Preview

Run the text model from a local MLX checkpoint such as `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`. Both `generate` and `serve` automatically use the checkpoint's MTP head for greedy decoding when available.

```sh
MODEL=/path/to/model
streamlx generate "$MODEL" --prompt "Write a binary search in Python."
streamlx serve "$MODEL"
```

Pipelined expert fetching (PEF) uses up to three tokens in flight by default. The self-gate times plain steps first, then drafted steps, and can switch between them. The head stays resident either way (about 1.69 GiB on Nano). For short or less predictable responses, `--draft-head none` can be faster. It leaves the head on disk and disables lookup drafts too. Both paths overlap the mixer and shared expert with SSD reads.

The following settings apply only to Mistral 5. Each can be set to `0` independently to disable that optimization.

| Default | Effect |
|---|---|
| `STREAMLX_M5_VOCAB=auto` | Rank tokens using a 2-bit projection on every other hidden channel. Score 2,048 candidates and the first 4,096 IDs with the original weights. This adds 120 MiB on NemoChonk Nano before expert pools are sized. |
| `STREAMLX_M5_LAZY_MIN=auto` | With adaptive K up to 3, use measured draft and verification costs and expected acceptance to decide whether to generate a second proposal. |
| `STREAMLX_M5_ADMIT=1` | After drafting, use a plain step if verifying is likely to take longer than producing the same number of tokens plainly. Applies to adaptive streamed decode. |

For comparisons, `STREAMLX_M5_LAZY_MIN=0.8` stops after the first proposal below 80% confidence. `STREAMLX_M5_VOCAB=32768` restricts drafting to the first 32,768 IDs and the last 256 committed pairs' token IDs. This can miss words in languages with many high IDs.

Both vocabulary settings approximate draft probabilities. The verifier still scores the full vocabulary. The self-gate uses a full 24-sample drafting probe when any of these optimizations is active.

## Python API

```python
from mlx_lm import generate
from streamlx.integrate import aggregate_stats, load_streaming_model

model, tokenizer, pools, reader = load_streaming_model("/path/to/model", 12 << 30)
print(generate(model, tokenizer, prompt="...", max_tokens=100))
print(aggregate_stats(pools))      # hits, misses, fetch time
```

## Limits

- Apple Silicon with macOS 14 or later (MLX's requirement) and Python 3.11 or later, one request at a time, local checkpoint directories.
- Pipelined decoding covers greedy requests; requests that sample or ask for logprobs decode plainly.
- On models with attention head size 256 (Qwen3.5 / 3.6), long prefills use MLX's fused attention kernel, which differs from the stock path in the last bits.
- Drafts checked in one forward (Inkling 2 Mini's draft head; any draft head or lookup drafts on a model whose experts are all in memory) go through other kernels than a forward of one token, so where two tokens are about tied the text can take the other one. `--draft-head none` decodes plainly.

## Inkling 2

Inkling 2 needs mlx-lm with its model, still an open pull request: [mlx-lm #2086](https://github.com/ml-explore/mlx-lm/pull/2086) has both Inkling-2-Small and the looped Inkling-2-Mini (twelve of its layers run three times a token). Install mlx-lm at the pull request's commit streamlx is tested with, then serve as usual:

```sh
pip install git+https://github.com/ml-explore/mlx-lm@e2b5bbd3bd9d186dea895e60802aa765e70b9d93
streamlx serve /path/to/model
```

Its chat template takes `reasoning_effort` instead of `enable_thinking`: `--chat-template-args '{"reasoning_effort": "none"}'` (at `none` it still writes a short reasoning block). Its layers run a fused visit, the same values in about half the kernels; `STREAMLX_FUSED=0` runs mlx-lm's.

The Mini's 16 GB 4-bit export fits a 32 GB Mac whole, with room for a long conversation. Served with the defaults, with a document of Python source in the prompt, the next turn restored from the SSD prompt cache:

| Context | Prefill (new tokens) | Decode | Next turn's first token | Peak memory |
|---|---|---|---|---|
| 4k | 206 tok/s | 20 tok/s | 0.9 s | 17.4 GiB |
| 16k | 195 tok/s | 18 tok/s | 0.6 s | 18.0 GiB |
| 32k | 171 tok/s | 15 tok/s | 0.8 s | 18.5 GiB |
| 64k | 129 tok/s | 12 tok/s | 1.2 s | 19.6 GiB |
| 128k | 90 tok/s | 8 tok/s | 1.9 s | 21.7 GiB |

v0.3; interfaces may change.
