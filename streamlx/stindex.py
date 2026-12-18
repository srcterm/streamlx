"""Safetensors byte-range index: tensor name -> (shard, absolute offset,
dtype, shape) and per-expert row ranges for stacked [n_experts, ...] tensors.

Header-only (no tensor data is read). Row-major layout means expert e of a
stacked tensor is one contiguous byte range: base + e * stride.
"""

from __future__ import annotations

import copy
import functools
import json
import re
import struct
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path

DTYPE_SIZE = {"U32": 4, "BF16": 2, "F16": 2, "F32": 4, "U8": 1, "U16": 2,
              "F8_E4M3": 1, "F8_E5M2": 1}
PROJS = ("gate_proj", "up_proj", "down_proj")
# inkling2: gate and up in one projection, gate rows even and up rows odd
FUSED = ("gate_up_proj", "down_proj")
# no gate (Mistral 5's w1, an activation, w2)
UNGATED = ("up_proj", "down_proj")
DS_PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj",
           "w13": "gate_up_proj"}
# global_scale: nvfp4's tensor scale, one float per expert
PARTS = ("weight", "scales", "biases", "global_scale")
# a float format's (bits, group size, mode) by bits x group size
_FP_MODES = {64: (4, 16, "nvfp4"), 128: (4, 32, "mxfp4"), 256: (8, 32, "mxfp8")}

# Single-pass pre-index patterns matching normalized tensor names (leading
# `language_model.` stripped) -> capture group 1 is the block base (`layers.i`,
# `mtp.s`, `mtp.layers.i`, ...).
_RE_SRC = re.compile(
    r"^(?:model\.)?(?:llm\.|language_model\.)?(.+?)\.mlp\.experts\."
    r"(w13|w2)_weight(_scale|_amax)?$")
_RE_DS = re.compile(
    r"^(?:model\.)?(.+?)\.(?:mlp|ffn)\.experts\.(w13|w[123])\."
    r"(weight|scales|biases|global_scale)$")
_RE_FUSED = re.compile(
    r"^(?:model\.)?(?:language_model\.)?(.+?)\.mlp\.experts\."
    r"(gate_up_proj|down_proj)\.(weight|scales|biases|global_scale)$")
_RE_SWITCH = re.compile(
    r"^(?:model\.)?(.+?)\.(?:mlp|ffn)\.switch_mlp\.(?:.+\.)?"
    r"(gate_proj|up_proj|down_proj)\.(weight|scales|biases|global_scale)$")
# a switch_mlp named w1, w2: no gate (with a w3 it would be DS_PROJ's)
_RE_SWITCH_W = re.compile(
    r"^(?:model\.)?(.+?)\.(?:mlp|ffn)\.switch_mlp\.(w[123])\."
    r"(weight|scales|biases|global_scale)$")


def default_group_size(mode: str) -> int:
    """mlx.nn's group size for a quantization mode that doesn't state one."""
    return {"mxfp4": 32, "mxfp8": 32, "nvfp4": 16}.get(mode, 64)


@functools.lru_cache(maxsize=16)
def _load_json(path: str, dev: int, ino: int, ctime_ns: int,
               mtime_ns: int, size: int) -> dict:
    return json.loads(Path(path).read_text())


def _read_json(path: Path) -> dict:
    st = path.stat()
    return _load_json(str(path.resolve()), st.st_dev, st.st_ino,
                      st.st_ctime_ns, st.st_mtime_ns, st.st_size)


def read_config(model_dir: str | Path) -> dict:
    """Read a checkpoint's config.json (cached; returns a fresh deep copy)."""
    return copy.deepcopy(_read_json(Path(model_dir) / "config.json"))


def read_weight_map(model_dir: str | Path) -> dict[str, str]:
    """Read a checkpoint's model.safetensors.index.json weight_map (cached copy)."""
    return dict(_read_json(Path(model_dir) / "model.safetensors.index.json")["weight_map"])


@dataclass(frozen=True)
class TensorLoc:
    path: str
    abs_start: int   # absolute file offset of tensor data
    dtype: str
    shape: tuple
    name: str = ""   # tensor key in the checkpoint
    # the values are computed at load from this tensor (the reader takes
    # them from the stock module, never from these bytes)
    derived: bool = False

    @property
    def row_stride(self) -> int:
        return prod(self.shape[1:]) * DTYPE_SIZE[self.dtype]

    def expert_range(self, e: int) -> tuple[str, int, int]:
        """(path, absolute offset, nbytes) of row e of a stacked tensor."""
        if not 0 <= e < self.shape[0]:
            raise IndexError(f"expert {e} out of range {self.shape[0]}")
        return self.path, self.abs_start + e * self.row_stride, self.row_stride


class SafetensorsIndex:
    def __init__(self, model_dir: str):
        self.model_dir = str(model_dir)
        self.tensors: dict[str, TensorLoc] = {}
        # the files stock mlx-lm loads: model-0000x-of-0000y.safetensors, or
        # a small checkpoint's single model.safetensors
        for shard_path in sorted(Path(self.model_dir).glob("model*.safetensors")):
            shard = str(shard_path)
            with open(shard, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                hdr = json.loads(f.read(hlen))
            data_base = 8 + hlen
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                a = info["data_offsets"][0]
                self.tensors[name] = TensorLoc(
                    path=shard, abs_start=data_base + a,
                    dtype=info["dtype"], shape=tuple(info["shape"]),
                    name=name)
        if not self.tensors:
            raise FileNotFoundError(
                f"no model*.safetensors under {model_dir}")
        self._switch: dict[str, dict[str, dict[str, TensorLoc]]] = {}
        for name, loc in self.tensors.items():
            norm = self._norm(name)
            if (m := _RE_SRC.match(norm)) is not None:
                base, proj, suffix = m.group(1), DS_PROJ[m.group(2)], m.group(3)
                if suffix is None:
                    n = loc.shape[-1] * DTYPE_SIZE[loc.dtype]
                    part, loc = "weight", replace(
                        loc, dtype="U32", shape=loc.shape[:-1] + (n // 4,))
                elif suffix == "_scale":
                    part, loc = "scales", replace(loc, dtype="U8")
                else:
                    part, loc = "global_scale", replace(loc, derived=True)
                self._switch.setdefault(base, {}).setdefault(proj, {})[part] = loc
                continue
            m = _RE_DS.match(norm) or _RE_FUSED.match(norm)
            if m is not None:
                base = m.group(1)
                proj = DS_PROJ.get(m.group(2), m.group(2))
                self._switch.setdefault(base, {}).setdefault(proj, {})[m.group(3)] = loc
                continue
            if (m := _RE_SWITCH.match(norm) or _RE_SWITCH_W.match(norm)) is not None:
                base, proj, part = m.group(1), m.group(2), m.group(3)
                self._switch.setdefault(base, {}).setdefault(proj, {})[part] = loc
        for projs in self._switch.values():
            if "w1" in projs:
                names = DS_PROJ if "w3" in projs else {"w1": "up_proj",
                                                       "w2": "down_proj"}
                for raw in [p for p in projs if p in names]:
                    projs[names[raw]] = projs.pop(raw)
        # Quantization table: bits/group_size come from here (mixed-precision
        # checkpoints override per path), shapes only cross-check. Keys are
        # normalized so mlx-vlm's "language_model." prefix matches either way.
        # An oQ DeepSeek-V4.1 export keeps its table under its own key.
        quant = {}
        try:
            raw = read_config(self.model_dir)
            quant = (raw.get("quantization")
                     or (raw.get("omlx_deepseek_v41") or {}).get("quantized_modules")
                     or {})
        except OSError:
            pass
        self._quant_default = {k: v for k, v in quant.items()
                               if not isinstance(v, dict)}
        self._quant_by_path = {self._norm(k): v for k, v in quant.items()
                               if isinstance(v, dict)}

    @staticmethod
    def _norm(key: str) -> str:
        return key.removeprefix("language_model.")

    def switch_triples(self, layer: int,
                       tag: str | None = None) -> dict[str, dict[str, TensorLoc]]:
        """{proj: {weight/scales[/biases][/global_scale]: TensorLoc}} for
        one MoE layer, over PROJS or, for inkling2's layout, FUSED, or for
        experts with no gate, UNGATED.

        `tag` overrides the module path for non-trunk MoE blocks (a draft
        head's, at `mtp.{s}` or `mtp.layers.{i}`). biases are optional (the
        float modes ship weight and scales only); weight and scales are
        required for every projection.
        """
        base = tag if tag is not None else f"layers.{layer}"
        out = self._switch.get(base, {})
        projs = (FUSED if "gate_up_proj" in out
                 else PROJS if "gate_proj" in out or not out else UNGATED)
        missing = [(p, q) for p in projs for q in ("weight", "scales")
                   if q not in out.get(p, {})]
        if missing:
            raise KeyError(f"layer {base}: missing switch tensors {missing}")
        return {p: dict(out[p]) for p in projs}

    def layer_expert_bytes(self, layer: int, tag: str | None = None) -> int:
        """Bytes for ONE expert of one layer (all projections+parts)."""
        return sum(loc.row_stride
                   for parts in self.switch_triples(layer, tag).values()
                   for loc in parts.values())

    def quant_params(
            self,
            triple: dict[str, TensorLoc]) -> tuple[int, int, int, int, str]:
        """(in_features, out_features, bits, group_size, mode) for one
        projection: bits/group_size/mode from the config's quantization
        table (per-path override, else top-level, else shape inference at
        the mode's group size, affine by default), verified against the
        packed weight/scales shapes. Byte scales under an affine entry are a
        float format the table leaves out (mlx-lm's inkling2 keeps the
        source's nvfp4 / mxfp8 experts): read off the shapes."""
        w, s = triple["weight"], triple["scales"]
        n_groups, packed = s.shape[-1], w.shape[-1]
        ov = self._quant_by_path.get(self._norm(w.name)[: -len(".weight")], {})
        bits = ov.get("bits", self._quant_default.get("bits"))
        gs = ov.get("group_size", self._quant_default.get("group_size"))
        mode = ov.get("mode", self._quant_default.get("mode", "affine"))
        if (s.dtype == "U8" and mode == "affine"
                and packed * 32 // n_groups in _FP_MODES):
            bits, gs, mode = _FP_MODES[packed * 32 // n_groups]
        if gs is None:
            gs = default_group_size(mode)
        in_features = n_groups * gs
        if bits is None:
            bits = packed * 32 // in_features
        if packed * 32 != in_features * bits or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"quant mismatch for {w.name}: W{w.shape} "
                             f"S{s.shape} with bits={bits} group_size={gs}")
        return in_features, w.shape[1], bits, gs, mode
