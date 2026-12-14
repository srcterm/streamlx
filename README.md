# streamlx

**A lightweight SSD-streaming engine for mixture-of-experts models on Apple Silicon.** It serves MoE checkpoints several times larger than RAM to a coding agent, with the stock model's output: DeepSeek-V4.1 runs on a MacBook Air. The dense part of the model stays in RAM; the routed experts stay on the SSD and are read when a token needs them.

## Quick start

```sh
pip install git+https://github.com/srcterm/streamlx

streamlx serve /path/to/model
```

That is an OpenAI-compatible server on `http://localhost:8080/v1` for a coding agent or any client. The model is a local MLX checkpoint directory; nothing else needs setting. Models think before they answer: `--chat-template-args '{"enable_thinking": false}'` turns it off. `streamlx generate /path/to/model --prompt "..."` runs one prompt and prints speed and memory figures.

## Features

![How streamlx serves a request](docs/pipeline.svg)

- **Pipelined expert fetching.** A checkpoint's MTP draft head puts several tokens in flight, staggered across each layer's routing boundary, so one token's expert reads hide behind the others' compute. Greedy output is unchanged, and a gate keeps plain decoding where that is faster ([paper](docs/pipelined-expert-fetching.pdf)).
- **Lookup drafts.** Where a reply repeats the conversation (a file written out again with an edit, a quoted function, a tool's output), the tokens that followed there are drafted and checked like a draft head's, with or without a head. Inkling-2-Mini writes a file from the prompt out again at 48 tok/s instead of 19.8.
- **Eviction by rank.** Where a layer's reads are slow enough to pay for it, a missed expert evicts the one the layer's router has ranked lowest lately, not the least recently used one. Inkling-2-Small reads 5.5% fewer bytes and decodes 6% faster.
- **Reads overlap compute.** A missed expert is read straight into its pool slot by parallel threads while the experts already in RAM run. Prefill reads each layer's experts once per chunk, the next layer's while this one computes.
- **Prompt cache on the SSD.** Prompts are stored as compressed segments shared across turns and conversations; a request restores its longest stored prefix and prefills only the rest.
- **Memory limit, on by default.** The pools shrink while a prompt chunk is prefilled and grow back for decoding, keeping MLX inside the GPU's working set.
- **Stock models and checkpoints.** Only the expert layer is swapped; checkpoints are read in place and the server is `mlx_lm.server`. MoE models with stacked `switch_mlp` experts run as they are; pipelined decoding needs a small adapter per architecture. About 10,600 lines of Python on `mlx`, `mlx-lm` and `mlx-vlm`, with no custom kernels.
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

On a tight memory budget, try `streamlx serve /path/to/model --memory-gib 9 --mlx-cache-gib auto`.
At the start of each request, `auto` compares the prefill plans for buffer caps of
2, 1.5, 1 and 0.5 GiB. It uses the largest cap that gives the fewest chunks for the
uncached history. If a smaller cap cannot save a pass over the experts, it keeps
2 GiB. The cap stays fixed for that request. The server may revise the remaining
chunks after measuring how much memory each one used.
When the server splits a long history into chunks shorter than 256 tokens, `auto`
can also use the first chunk's measured peak to replan the rest.
Different chunk boundaries can change rounding and generated text, even with greedy decoding.
For example, an agent may request two files in separate turns instead of together.
A number fixes the cap. With `--memory-gib 0`, `auto` stays at 2 GiB.

`STREAMLX_EVICT=lru` evicts the least recently used expert, `rank` ranks every layer (default `auto`); `STREAMLX_LOOKUP=0` turns off lookup drafts; `STREAMLX_KEEPALIVE=0` turns off the small GPU jobs that keep the GPU at speed while a decode waits on reads.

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
