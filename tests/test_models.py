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


def test_frozen_probe_and_cache(tmp_path):
    from q1.probe import FrozenVideoFeatures, embedded_dataset, probe_head

    class Encoder(torch.nn.Module):
        def forward(self, x):
            assert x.shape[2] == 14 and torch.equal(x[:, :, 12], x[:, :, 13])
            return torch.ones(x.size(0), 2, 768)

    class Data:
        rows = ({"video_id": "abc", "label": 1},)

        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return torch.randn(3, 13, 32, 64), 1, "abc"

    encoder = FrozenVideoFeatures(Encoder())
    first = embedded_dataset(encoder, Data(), torch.device("cpu"), tmp_path, "train", 0)
    reused = embedded_dataset(None, Data(), torch.device("cpu"), tmp_path, "train", 0)
    assert torch.equal(first[0][0], reused[0][0])
    assert probe_head()(first[0][0]).shape == (2,)


def test_gpu_isolation(monkeypatch):
    from train import check_device

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Tesla T4")
    check_device({"gpu": "NVIDIA L4"}, True)
    with pytest.raises(RuntimeError):
        check_device({"gpu": "NVIDIA L4"}, False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError):
        check_device({"gpu": "NVIDIA L4"}, True)
