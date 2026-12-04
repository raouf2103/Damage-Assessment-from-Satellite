"""Tests des modules torch avec le mini ViT aléatoire (aucun téléchargement). À lancer sur Kaggle : !pytest -q tests"""
import os, sys
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xbdp import nets, seg, train


def test_siamese_forward_backward():
    net = nets.SiameseViT(arch="tiny", img_size=64, unfreeze_last=2)
    a, b, m = torch.rand(3, 3, 64, 64), torch.rand(3, 3, 64, 64), (torch.rand(3, 1, 64, 64) > .5).float()
    out = net(a, b, m); assert out.shape == (3, 4)
    train.ordinal_ce(out, torch.tensor([0, 1, 3])).backward()
    assert any(p.grad is not None for p in net.head.parameters())
    assert all(not p.requires_grad for p in net.vit.proj.parameters())          # seuls les derniers blocs sont dégelés


def test_vitunet_shapes_and_loss():
    net = nets.ViTUNet(arch="tiny", unfreeze_last=2)
    a = torch.rand(2, 3, 224, 224); out = net(a, a); assert out.shape == (2, 5, 224, 224)
    tgt = torch.randint(0, 5, (2, 224, 224)); tgt[0, :20] = 255
    loss = seg.seg_loss(out, tgt, torch.tensor([.3, 1, 3, 3, 2.])); loss.backward(); assert torch.isfinite(loss)


def test_predict_scene_and_render():
    import numpy as np
    net = nets.ViTUNet(arch="tiny", unfreeze_last=0)
    pre = (np.random.rand(256, 300, 3) * 255).astype("uint8"); prob = seg.predict_scene(net, pre, pre, device=torch.device("cpu"))
    assert prob.shape == (5, 256, 300) and np.allclose(prob.astype("float32").sum(0), 1, atol=1e-2)
    assert seg.render_damage_map(pre, prob).shape == pre.shape


# ---- ajouts v2.1 : ConvNeXt-T, LLRD, TTA, EMA + préchargement (non exécutés dans l'environnement de développement sans torch : à lancer sur Kaggle) ----
def test_convnext_siamese_forward_backward():
    pytest.importorskip("torchvision")
    net = nets.SiameseViT(arch="convnext_tiny", img_size=64, unfreeze_last=2, pretrained=False)
    a, b, m = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64), (torch.rand(2, 1, 64, 64) > .5).float()
    out = net(a, b, m); assert out.shape == (2, 4)
    train.ordinal_ce(out, torch.tensor([0, 3])).backward()
    assert all(not p.requires_grad for p in net.vit.features[0].parameters())          # le stem reste gelé


def test_param_groups_llrd():
    net = nets.SiameseViT(arch="tiny", img_size=64, unfreeze_last=4)
    lrs = sorted({round(g["lr"], 9) for g in net.param_groups(1e-3, 1e-4, 0.01, layer_decay=0.5)})
    assert 1e-3 in lrs and any(abs(l - 1.25e-5) < 1e-9 for l in lrs) and any(abs(l - 1e-4) < 1e-9 for l in lrs)


def test_tta_views():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).view(2, 3, 4, 4)
    v8 = train.tta_views(x, x, x[:, :1], 8); assert len(v8) == 8 and v8[0][0].shape == x.shape and v8[0][2].shape == (2, 1, 4, 4)
    assert len({tuple(v[0].flatten().tolist()) for v in v8}) == 8                       # 8 vues toutes différentes
    assert len(train.tta_views(x, x, x[:, :1], 3)) == 3 and len(train.tta_views(x, x, x[:, :1], 0)) == 1


class _FakeP:
    def __init__(self, n=48, s=32):
        import numpy as np, pandas as pd
        r = np.random.default_rng(0)
        self.pre, self.post = (r.integers(0, 255, (n, s, s, 3), dtype=np.uint8) for _ in range(2))
        self.mask = (r.random((n, s, s)) > .5).astype(np.uint8) * 255
        self.meta = pd.DataFrame({"row": np.arange(n), "cls": r.integers(0, 4, n)})


def test_fit_classifier_ema_preload_tta8():
    import numpy as np
    P = _FakeP(); tr, va = train.CropDS(P, np.arange(32), augment=True, preload=True), train.CropDS(P, np.arange(32, 48), preload=True)
    net = nets.SiameseViT(arch="tiny", img_size=32, unfreeze_last=2)
    net, h = train.fit_classifier(net, tr, va, epochs=2, bs=8, num_workers=0, ema_decay=0.9, layer_decay=0.8, patience=2, log=lambda *a: None)
    assert len(h) >= 1
    p = train.predict_proba(net, va, tta=8, num_workers=0); assert p.shape == (16, 4) and np.allclose(p.sum(1), 1, atol=1e-4)
