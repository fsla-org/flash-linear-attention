# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""fla's FSLA is a thin wrapper: it builds fsla's own layer from fsla's own declaration (or its JSON) and passes every
call through."""
import json

import pytest
import torch

fsla = pytest.importorskip("fsla")

from fla.layers import fsla as fsla_layer  # noqa: E402
from fla.layers.fsla import DEFAULT_ROUTING, FSLA, decode, encode  # noqa: E402

Term = fsla.RoutingTerm
ROUTING = fsla.Routing(topology=(8, 8), write=Term((fsla.entmax(1.5), fsla.softmax())),
                       read=(Term((fsla.softmax(), fsla.tied())),), bias=True)


def _built(routing):
    torch.manual_seed(0)
    wrapped = FSLA(hidden_size=128, num_heads=2, routing=routing, d_v=64, layer_idx=0)
    return wrapped, dict(wrapped.layer.named_parameters())


def test_the_wrapper_holds_exactly_fslas_layer_built_from_the_same_objects():
    wrapped, params = _built(ROUTING)
    torch.manual_seed(0)
    reference = fsla.FSLA(ROUTING, hidden_size=128, num_heads=2, d_v=64, layer_idx=0)
    expected = dict(reference.named_parameters())
    assert type(wrapped.layer) is fsla.FSLA and wrapped.routing == ROUTING
    assert sorted(params) == sorted(expected)
    assert all(torch.equal(params[name], expected[name]) for name in params)
    assert wrapped.topology == ROUTING.topology
    assert wrapped.get_stats() == {"d_v": 64, "n_heads": 2, "num_chunks": 64, "state_floats": 2 * 64 * 65}
    assert wrapped.state_size(sequence_length=4096) == 2 * 64 * 65


@pytest.mark.parametrize("routing", [
    ROUTING,
    fsla.Routing(topology=(16,), write=Term((fsla.softmax(),)), read=(Term((fsla.softmax(),)),)),
    fsla.Routing(topology=(4, 16), write=Term((fsla.entmax(2.0), fsla.entmax(1.5)), gain=False),
                 read=(Term((fsla.tied(), fsla.softmax()), gain=True),)),
    fsla.Routing(topology=(8, 8), write=Term((fsla.softmax(), fsla.entmax(1.5)), gain=True),
                 read=(Term((fsla.tied(), fsla.entmax(1.5))), Term((fsla.softmax(), fsla.softmax()), gain=False),
                       Term((fsla.entmax(2.0), fsla.tied()), gain=True)), gain_bias_init=0.5),
])
def test_every_routing_survives_json_exactly(routing):
    decoded = decode(json.loads(json.dumps(encode(routing))))
    assert decoded == routing
    assert [t.gain for t in (decoded.write, *decoded.read)] == [t.gain for t in (routing.write, *routing.read)]
    assert encode(decoded) == encode(routing)


def test_a_routing_is_written_as_its_declaration():
    assert encode(ROUTING) == {
        "type": "Routing", "topology": [8, 8],
        "write": {"type": "RoutingTerm", "levels": [{"type": "EntmaxActivation", "alpha": 1.5},
                                                    {"type": "SoftmaxActivation"}], "gain": True},
        "read": [{"type": "RoutingTerm", "levels": [{"type": "SoftmaxActivation"}, {"type": "tied"}], "gain": True}],
        "gain_bias_init": None, "bias": True}
    assert decode(DEFAULT_ROUTING) == fsla.Routing(topology=(16,), write=Term((fsla.softmax(),)),
                                                   read=(Term((fsla.softmax(),)),))


def test_objects_and_their_json_build_the_same_layer():
    _, from_objects = _built(ROUTING)
    _, from_json = _built(json.loads(json.dumps(encode(ROUTING))))
    assert all(torch.equal(from_objects[name], from_json[name]) for name in from_objects)


def test_the_layer_takes_no_decay():
    with pytest.raises(TypeError, match="decay"):
        FSLA(hidden_size=128, num_heads=2, routing=ROUTING, decay={"type": "LearnedDecay"})
    assert FSLA(hidden_size=128, num_heads=2, routing=ROUTING).layer.decay is None


def test_a_name_fsla_does_not_export_is_refused():
    with pytest.raises(ValueError, match="fsla package exports"):
        decode({"type": "os", "width": 8})


def test_what_fsla_refuses_it_refuses_with_fslas_own_error():
    with pytest.raises(ValueError, match="depth"):
        decode({"type": "Routing", "topology": [8], "write": {"type": "RoutingTerm", "levels": [{"type": "SoftmaxActivation"}]},
                "read": [{"type": "RoutingTerm", "levels": [{"type": "SoftmaxActivation"}, {"type": "SoftmaxActivation"}]}]})


def test_what_fsla_refuses_the_wrapper_refuses_with_fslas_own_error():
    layer = FSLA(hidden_size=128, num_heads=2, routing=ROUTING, layer_idx=0).eval()
    with pytest.raises(Exception) as through_wrapper:
        layer(torch.randn(1, 4, 128), cu_seqlens=torch.tensor([0, 4]))
    with pytest.raises(Exception) as direct:
        layer.layer(torch.randn(1, 4, 128), cu_seqlens=torch.tensor([0, 4]))
    assert type(through_wrapper.value) is type(direct.value)
    assert str(through_wrapper.value) == str(direct.value)


def test_without_fsla_the_layer_refuses_at_construction(monkeypatch):
    monkeypatch.setattr(fsla_layer, "fsla", None)
    with pytest.raises(ImportError, match="fsla"):
        FSLA(hidden_size=128, num_heads=2, routing=DEFAULT_ROUTING)
