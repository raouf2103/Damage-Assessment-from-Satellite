"""Extract frozen-encoder embeddings for xBD before/after crops.
Output per split: <out>/<split>_<arch>.npz with pre, post, y, event, image.
Needs internet ON on Kaggle (torch.hub) for the weights.
"""
import argparse, glob, os
import numpy as np, pandas as pd, torch

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def find_key(keys, names):
    for k in keys:
        if any(n in k.lower() for n in names):
            return k
    raise KeyError(f"none of {names} in {list(keys)}")


def load_model(arch, device):
    if arch.startswith("dinov2"):
        m = torch.hub.load("facebookresearch/dinov2", arch)
    elif arch == "resnet50":
        import torchvision
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        m.fc = torch.nn.Identity()
    else:
        raise ValueError(arch)
    return m.eval().to(device).half()


@torch.no_grad()
def embed(model, arr, device, size, bs=256):
    out = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(arr[i:i + bs])
        if x.shape[-1] == 3:  # NHWC -> NCHW
            x = x.permute(0, 3, 1, 2)
        x = x.float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(device).half()
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="dinov2_vits14")
    ap.add_argument("--splits", nargs="+", default=["train_bal", "test"])
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.arch, dev)

    for split in a.splits:
        dst = f"{a.out}/{split}_{a.arch}.npz"
        if os.path.exists(dst):
            print(split, "already done"); continue
        meta = pd.read_csv(f"{a.cache}/{split}/meta.csv")
        shards = sorted(glob.glob(f"{a.cache}/{split}/shard_*.npz"))
        pre_l, post_l = [], []
        for s in shards:
            z = np.load(s)
            if s == shards[0]:
                print("shard keys:", {k: z[k].shape for k in z.files})
            kp, ko = find_key(z.files, ["pre", "before"]), find_key(z.files, ["post", "after"])
            pre_l.append(embed(model, z[kp], dev, a.size))
            post_l.append(embed(model, z[ko], dev, a.size))
            print(split, os.path.basename(s), "done", flush=True)
        pre, post = np.concatenate(pre_l), np.concatenate(post_l)
        assert len(pre) == len(meta), f"{len(pre)} embeddings vs {len(meta)} meta rows"
        keep = ~((meta.black_pre > 0.05) | (meta.black_post > 0.05)).values
        y = meta.subtype.map({c: i for i, c in enumerate(CLASSES)}).values.astype(np.int8)
        np.savez_compressed(
            dst, pre=pre[keep], post=post[keep], y=y[keep],
            event=meta.event.values[keep].astype(str),
            image=meta.image.values[keep].astype(str),
        )
        print(split, "saved", keep.sum(), "rows ->", dst)


if __name__ == "__main__":
    main()