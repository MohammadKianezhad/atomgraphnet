import dgl
import pytest
import torch

from atomgraphnet.model import AtomGraphNet, ModelConfig, MoEEdgeBlock, MoENodeBlock
from atomgraphnet.model.blocks import aggregate


def random_graph(n=40, e=200, classes=3, node_in=10):
    src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
    g = dgl.graph((src, dst), num_nodes=n)
    g.ndata["x"] = torch.randn(n, node_in)
    g.edata["x"] = torch.randn(e, 4)
    g.ndata["domain"] = torch.nn.functional.one_hot(torch.randint(0, classes, (n,)), classes).float()
    return g


def small(**kw):
    return ModelConfig(node_in=10, hidden_dim=16, processor_size=2, **kw)


@pytest.mark.parametrize("moe", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("routing", ["fixed", "learned"])
def test_forward_backward(moe, routing):
    g = random_graph()
    model = AtomGraphNet(small(moe_nodes=moe[0], moe_edges=moe[1], routing=routing))
    out = model(g)
    assert out.shape == (40, 3)
    out.pow(2).sum().backward()
    assert model.node_encoder[0].weight.grad is not None


def test_fixed_node_routing_uses_class_expert():
    torch.manual_seed(0)
    block = MoENodeBlock(dim=8, routing="fixed")
    n, e = 30, 90
    src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
    h, ef = torch.randn(n, 8), torch.randn(e, 8)
    dom = torch.nn.functional.one_hot(torch.randint(0, 3, (n,)), 3).float()
    out = block(ef, h, src, dst, dom)
    x = torch.cat([aggregate(ef, dst, n), h], 1)
    expected = torch.stack([block.experts[int(c)](x[i]) for i, c in enumerate(dom.argmax(1))])
    torch.testing.assert_close(out, h + expected)


def test_fixed_edge_routing_uses_pair_expert():
    torch.manual_seed(0)
    block = MoEEdgeBlock(dim=8, routing="fixed")
    n, e = 30, 90
    src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
    h, ef = torch.randn(n, 8), torch.randn(e, 8)
    cls = torch.randint(0, 3, (n,))
    dom = torch.nn.functional.one_hot(cls, 3).float()
    out = block(ef, h, src, dst, dom)
    x = torch.cat([ef, h[src], h[dst]], 1)
    pair = cls[src] * 3 + cls[dst]
    expected = torch.stack([block.experts[int(p)](x[i]) for i, p in enumerate(pair)])
    torch.testing.assert_close(out, ef + expected)


def test_learned_gate_starts_at_class_prior():
    block = MoENodeBlock(dim=8, routing="learned", hard=False, prior_scale=4.0)
    n, e = 20, 50
    src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
    h, ef = torch.randn(n, 8), torch.randn(e, 8)
    dom = torch.nn.functional.one_hot(torch.randint(0, 3, (n,)), 3).float()
    out = block(ef, h, src, dst, dom)
    x = torch.cat([aggregate(ef, dst, n), h], 1)
    gates = torch.softmax(4.0 * dom, 1)
    expected = sum(gates[:, k:k + 1] * block.experts[k](x) for k in range(3))
    torch.testing.assert_close(out, h + expected)


def test_hard_straight_through_has_gate_gradient():
    block = MoENodeBlock(dim=8, routing="learned", hard=True, straight_through=True)
    nn_last = block.gate.last_linear
    n, e = 20, 50
    src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
    dom = torch.nn.functional.one_hot(torch.randint(0, 3, (n,)), 3).float()
    block(torch.randn(e, 8), torch.randn(n, 8), src, dst, dom).sum().backward()
    assert nn_last.weight.grad is not None and nn_last.weight.grad.abs().sum() > 0


def test_save_load(tmp_path):
    model = AtomGraphNet(small())
    path = tmp_path / "m.pt"
    model.save(str(path), extra=1)
    loaded, ckpt = AtomGraphNet.load(str(path))
    g = random_graph()
    torch.testing.assert_close(model(g), loaded(g))
    assert ckpt["extra"] == 1


def test_expert_usage():
    model = AtomGraphNet(small())
    model(random_graph())
    usage = model.expert_usage()
    assert usage["node"].shape == (3,) and usage["edge"].shape == (9,)
    torch.testing.assert_close(usage["node"].sum(), torch.tensor(1.0))
