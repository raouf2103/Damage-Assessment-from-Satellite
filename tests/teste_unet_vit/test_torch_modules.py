import numpy as np
import pytest

torch = pytest.importorskip("torch")
from xbd.losses import OrdinalCELoss
from xbd.models import SiameseViT, layerwise_param_groups
from xbd.train import FinetuneConfig, prepare_pair, random_dihedral_pair, predict_logits


def test_ordinal_loss_penalises_distant_errors_more():
    crit = OrdinalCELoss(4, lam=1.0)
    target = torch.tensor([0])
    near = torch.tensor([[0.0, 4.0, 0.0, 0.0]])    # prédit « mineur »
    far = torch.tensor([[0.0, 0.0, 0.0, 4.0]])     # prédit « détruit »
    assert crit(far, target) > crit(near, target)
    assert crit(torch.tensor([[9.0, 0, 0, 0]]), target) < 0.01


def test_ordinal_loss_lam_zero_equals_ce():
    x, t = torch.randn(8, 4), torch.randint(0, 4, (8,))
    assert torch.allclose(OrdinalCELoss(4, lam=0.0)(x, t), torch.nn.functional.cross_entropy(x, t))


def test_dihedral_applies_same_transform_to_pair():
    gen = torch.Generator().manual_seed(0)
    a = torch.rand(16, 3, 8, 8)
    a2, b2 = random_dihedral_pair(a, a.clone(), gen)
    assert torch.equal(a2, b2) and not torch.equal(a2, a)


class _TinyViT(torch.nn.Module):
    embed_dim = 8
    def __init__(self):
        super().__init__()
        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, 8)); self.pos_embed = torch.nn.Parameter(torch.zeros(1, 1, 8))
        self.patch_embed = torch.nn.Conv2d(3, 8, 16, 16)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(4)])
        self.norm = torch.nn.LayerNorm(8)
    def forward(self, x):
        z = self.patch_embed(x).mean((2, 3))
        for b in self.blocks: z = b(z)
        return self.norm(z)


def test_siamese_forward_and_llrd_groups():
    m = SiameseViT(_TinyViT(), n_classes=4)
    out = m(torch.rand(5, 3, 32, 32), torch.rand(5, 3, 32, 32))
    assert out.shape == (5, 4)
    groups = layerwise_param_groups(m, lr=1e-4, head_lr=1e-3, weight_decay=0.05, layer_decay=0.5, n_freeze_blocks=2)
    assert not m.backbone.blocks[0].weight.requires_grad and not m.backbone.blocks[1].weight.requires_grad
    assert m.backbone.blocks[3].weight.requires_grad
    lrs = sorted({round(g["lr"], 10) for g in groups})
    assert lrs[-1] == 1e-3 and lrs[0] < 1e-4        # tête > backbone ; couches basses plus faibles
    assert all(g["weight_decay"] in (0.0, 0.05) for g in groups)


def test_prepare_pair_shapes_and_bgr_flip():
    cfg = FinetuneConfig(img_size=32, bgr=True)
    pre = np.zeros((2, 16, 16, 3), np.uint8); pre[..., 0] = 255        # canal bleu en BGR
    a, _ = prepare_pair(pre, pre, cfg, torch.device("cpu"))
    assert a.shape == (2, 3, 32, 32)
    assert a[0, 2].mean() > a[0, 0].mean()                              # le bleu doit se retrouver en canal RGB n°2
