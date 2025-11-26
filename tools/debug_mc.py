import torch, numpy as np, sys
sys.path.insert(0, "src")
from run_training import get_torchvision_dm  # or import your model factory
import query.query_uncertainty as qu
import argparse
import os
import importlib
import sys
sys.path.insert(0, "src")

def enable_dropout_only(model):
    """Set Dropout layers to train mode, BatchNorm layers to eval mode."""
    from torch.nn.modules.dropout import _DropoutNd
    for m in model.modules():
        if isinstance(m, _DropoutNd):
            m.train()
        elif isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()

def test_model_mc(model, device='cpu', B=4, D=2048, k=50):
    x = torch.randn(B, D).to(device)
    out = model(x, agg=False, k=k)  # expected [B,k,C] or [B,1,C] or [B,C]
    print("model output shape:", out.shape)
    if out.dim() == 3:
        probs = torch.sigmoid(out)
        mc_std = probs.std(dim=1).detach().cpu().numpy()  # [B,C]
        print("MC std mean:", float(mc_std.mean()), "max:", float(mc_std.max()), "min:", float(mc_std.min()))
        # quick MI compute (per-class) to sanity-check scale
        mean_p = probs.mean(dim=1)
        eps = 1e-8
        H_mean = - (mean_p * torch.log(mean_p + eps) + (1 - mean_p) * torch.log(1 - mean_p + eps))
        H_each = - (probs * torch.log(probs + eps) + (1 - probs) * torch.log(1 - probs + eps))
        E_H = H_each.mean(dim=1)
        MI = (H_mean - E_H).detach().cpu().numpy()
        print("MI mean:", float(MI.mean()), "MI std:", float(MI.std()), "MI max:", float(MI.max()))
    else:
        print("Model returned no MC dimension; check model implementation or call signature.")

def fake_model_factory(C=12, seed=0, noise_scale=1.0):
    class FakeModel:
        def __init__(self, C, seed, noise_scale):
            self.C = C
            self.seed = seed
            self.noise_scale = noise_scale
            self.rng = np.random.RandomState(seed)
        def __call__(self, x, agg=False, k=1):
            B = x.shape[0]
            if k is None or k <= 1:
                out = torch.from_numpy(self.rng.randn(B, self.C).astype(np.float32) * self.noise_scale)
                return out
            out = np.zeros((B, k, self.C), dtype=np.float32)
            for i in range(B):
                out[i] = self.rng.randn(k, self.C).astype(np.float32) * self.noise_scale + (x[i].mean().item() * 0.0)
            return torch.from_numpy(out)
    return FakeModel(C, seed, noise_scale)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("fake","ckpt"), default="fake")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--D", type=int, default=2048)
    p.add_argument("--C", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=1.0, help="noise scale for fake model MC variance")
    # ckpt args
    p.add_argument("--ckpt", type=str, default=None, help="path to Lightning .ckpt")
    p.add_argument("--model-module", type=str, default=None, help="python module path for the LightningModule (e.g. models.classifier)")
    p.add_argument("--model-class", type=str, default=None, help="class name of LightningModule (e.g. MyLitModule)")
    args = p.parse_args()

    if args.mode == "fake":
        print("Running fake-model MC debug")
        model = fake_model_factory(C=args.C, seed=args.seed, noise_scale=args.noise)
        test_model_mc(model, device="cpu", B=args.B, D=args.D, k=args.k)
    else:
        if not args.ckpt or not args.model_module or not args.model_class:
            print("CKPT mode requires --ckpt, --model-module and --model-class")
            print("Example:")
            print("  tools\\debug_mc.py --mode ckpt --ckpt experiments\\...\\loop-0\\checkpoints\\epoch=0-step=1.ckpt --model-module models.classifier --model-class MyLitModule --k 50")
            return
        print("Loading checkpoint:", args.ckpt)
        mod = importlib.import_module(args.model_module)
        cls = getattr(mod, args.model_class)
        # load on CPU
        model = cls.load_from_checkpoint(args.ckpt, map_location="cpu")
        model.eval()
        enable_dropout_only(model)
        # call test
        test_model_mc(model, device="cpu", B=args.B, D=args.D, k=args.k)

if __name__ == "__main__":
    main()