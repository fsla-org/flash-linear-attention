# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""FSLA in FLA's mixer contract: a thin wrapper over the standalone ``fsla`` package's layer.

``fsla`` owns the model -- the route producer, the recurrence, the op and its envelope.
This file adds exactly what FLA's mixer contract needs and nothing that computes FSLA:

1. construction from ``fsla``'s own declaration: the routing is a ``fsla.Routing`` (its topology, its write term and
   read terms -- each a product of activations with its own gain -- and projection bias), also accepted as its JSON
   (:func:`encode` / :func:`decode`: the ``fsla`` name and its own constructor arguments), so an HF config carries
   exactly ``fsla``'s vocabulary and nothing translates it. The layer takes what ``fsla``'s v1 layer takes -- the routing, ``hidden_size``, ``num_heads``, ``d_v``
   and ``layer_idx`` -- and no decay;
2. FLA's call convention: ``forward(hidden_states, attention_mask, past_key_values,
   use_cache, ...)`` returning ``(o, None, past_key_values)``, the layer's continuation
   carried in the cache's ``recurrent_state``. FSLA requires unmasked input.
3. FLA's logical state counts from the routing and per-head value width.

What ``fsla`` refuses, this refuses, by passing the call through: a configuration outside
the built envelope, training before the native backward, prefill while the kernel is
rebuilt. There is no second implementation to fall back on.

``fsla`` is an optional dependency: ``fla`` imports without it, and constructing :class:`FSLA` without it raises.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from fla.layers.utils import get_layer_cache, update_layer_cache

try:
    import fsla
except ImportError:
    fsla = None

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.utils import Cache


def _require_fsla() -> None:
    if fsla is None:
        raise ImportError("fla.layers.FSLA needs the `fsla` package (https://github.com/Blakexx/fsla)")


def encode(value: Any) -> Any:
    """A ``fsla`` routing value as JSON: ``{"type": <its fsla name>, **its constructor arguments}``, recursively.

    A ``fsla.Routing`` is written as its declaration -- ``topology`` (the widths), ``write`` (a ``RoutingTerm``), ``read``
    (its ``RoutingTerm`` list), ``gain_bias_init`` and ``bias`` -- since its topology is derived from them, not a field
    to write back. A ``RoutingTerm`` is its ``levels`` and its resolved ``gain`` (``True`` or ``False``, never ``None``),
    so decoding it is exact. The tied marker is written as its constructor, ``{"type": "tied"}``. Plain values pass
    through, and tuples and lists are JSON arrays.
    """
    if fsla is not None and isinstance(value, fsla.Routing):
        return {"type": "Routing", "topology": list(value.topology.widths), "write": encode(value.write),
                "read": encode(value.read), "gain_bias_init": value.gain_bias_init, "bias": value.bias}
    if fsla is not None and isinstance(value, type(fsla.tied())):
        return {"type": "tied"}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"type": type(value).__name__,
                **{f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value) if f.init}}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def decode(blob: Any) -> Any:
    """The ``fsla`` object a JSON blob names: the ``fsla`` export ``<type>`` called with its decoded arguments. A JSON
    array is a tuple, as ``fsla``'s declarations take them; ``fsla`` objects and plain values pass through."""
    if isinstance(blob, (list, tuple)):
        return tuple(decode(item) for item in blob)
    if not isinstance(blob, dict) or "type" not in blob:
        return blob
    _require_fsla()
    name = blob["type"]
    if name not in fsla.__all__:
        raise ValueError(f"{name!r} is not a name the fsla package exports")
    maker = getattr(fsla, name)
    return maker(**{key: decode(value) for key, value in blob.items() if key != "type"})


#: the default routing: one dense level of 16 digits, softmax on both sides
DEFAULT_ROUTING = {"type": "Routing", "topology": [16],
                   "write": {"type": "RoutingTerm", "levels": [{"type": "SoftmaxActivation"}]},
                   "read": [{"type": "RoutingTerm", "levels": [{"type": "SoftmaxActivation"}]}]}


class FSLA(nn.Module):
    """Routed linear attention as an FLA mixer, over ``fsla.FSLA`` built from a ``fsla.Routing``.

    Args:
        hidden_size: model width (``fsla.FSLA``'s ``hidden_size``).
        num_heads: the write heads (``fsla.FSLA``'s ``num_heads``); each is read by the routing's read heads.
        routing: the declared routing, ``fsla.Routing(topology=..., write=fsla.RoutingTerm(...), read=(fsla.RoutingTerm(...), ...),
            gain_bias_init=..., bias=...)``, or its JSON (:func:`encode`).
        d_v: per-head value width (``fsla.FSLA``'s ``d_v``).
        layer_idx: this layer's index in the cache.
    """

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 8,
        routing: Any = DEFAULT_ROUTING,
        d_v: int = 64,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        _require_fsla()
        self.layer = fsla.FSLA(decode(routing), hidden_size=hidden_size, num_heads=num_heads, d_v=d_v, layer_idx=layer_idx)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.d_v = d_v
        self.layer_idx = layer_idx

    @property
    def routing(self):
        return self.layer.routing

    @property
    def topology(self):
        return self.routing.topology

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, None, Cache | None]:
        if output_attentions:
            raise NotImplementedError("FSLA has no attention matrix to return")
        if attention_mask is not None:
            raise NotImplementedError("FSLA requires unmasked input. Omit attention_mask.")
        cached = get_layer_cache(self, past_key_values)
        if cached is not None and cached["recurrent_state"] is not None:
            continuation = fsla.LayerContinuation(state=cached["recurrent_state"])
        else:
            continuation = (fsla.LayerContinuation(state=self.layer.new_state(hidden_states.shape[0], hidden_states.device))
                            if use_cache else None)
        o, continuation = self.layer(hidden_states, continuation=continuation, **kwargs)
        if use_cache:
            update_layer_cache(self, past_key_values, recurrent_state=continuation.state,
                               offset=hidden_states.shape[1])
        return o, None, past_key_values

    def get_stats(self) -> dict:
        """Report logical state capacity per sequence, excluding storage padding."""
        return {
            "d_v": self.d_v,
            "n_heads": self.num_heads,
            "num_chunks": self.topology.N,
            "state_floats": self.state_size(),
        }

    def state_size(self, sequence_length: int | None = None, **kwargs) -> int:
        return self.num_heads * self.topology.N * (self.d_v + 1)


__all__ = ["DEFAULT_ROUTING", "FSLA", "decode", "encode"]
