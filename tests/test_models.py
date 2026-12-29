import numpy as np
import pytest

torch = pytest.importorskip("torch")
from q1.models import MotionGate, build
from train import resize


@pytest.mark.parametrize("name", ["x3d_s", "x3d_s_mg", "r2plus1d_18", "swin3d_t"])
def test_rectangular(name):
    torch.set_num_threads(2)
    model = build(name, False).eval()
    with torch.no_grad():
        scores = model(torch.rand(1, 3, 13, 64, 96))
    assert scores.shape == (1, 2) and torch.isfinite(scores).all()


def test_gate_and_letterbox():
    mod = MotionGate()
    x = torch.rand(2, 8, 5, 5, 8)
    assert torch.equal(x, mod(x))
    mod(x).sum().backward()
    assert mod.alpha.grad.abs() > 0
    assert sum(p.numel() for p in mod.parameters()) < 500000
    sample = np.zeros((64, 128, 3), np.uint8)
    assert resize(sample, "ap_sar", [64, 64])[0].min() == 115
    assert resize(sample, "stretch", [64, 64])[0].max() == 0


def test_gate_arithmetic_budget():
    # Conservative bound for the extra operations vs baseline Conv3d FLOPs.
    # Charge each multiply-add twice and count absolute values and reductions.
    model = build("x3d_s_mg", False).eval()
    conv = []
    overhead = []

    def count(module, args, out):
        if isinstance(module, MotionGate):
            # Both temporal lags, residual scaling, sigmoid and padding.
            overhead.append(12 * out.numel() + 32 * out[:, 0].numel())
        elif isinstance(module, torch.nn.Conv3d):
            cost = 2 * out.numel() * module.weight[0].numel()
            (overhead if module in list(model.blocks[-2].modules()) else conv).append(
                cost
            )

    for module in model.modules():
        if isinstance(module, (MotionGate, torch.nn.Conv3d)):
            module.register_forward_hook(count)
    with torch.no_grad():
        model(torch.rand(1, 3, 13, 96, 160))
    # Include the extra temporal reduction of the dual-scale head.
    assert (sum(overhead) + 3 * 432 * 13) / sum(conv) < 0.05
