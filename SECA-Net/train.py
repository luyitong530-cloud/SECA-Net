import argparse, os, torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from evaluate.data import get_loader
try:
    from model.SECANet import SECANet
except Exception:
    from model.EMSDIFNet import EMSDIFNet as SECANet
try:
    from model.losses import SECALoss
except Exception:
    from model.losses import EMSLoss as SECALoss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--batchsize", type=int, default=1)
    p.add_argument("--lambda_edge", type=float, default=0.25)
    p.add_argument("--trainset", type=str, default="DUTS-TR")
    p.add_argument("--dataset_root", type=str, default="./data/TrainDataset")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default="models/checkpoint")
    args = p.parse_args()

    img = os.path.join(args.dataset_root, args.trainset, f"{args.trainset}-Image")
    gt  = os.path.join(args.dataset_root, args.trainset, f"{args.trainset}-Mask")
    ed  = os.path.join(args.dataset_root, args.trainset, f"{args.trainset}-Edge")

    loader = get_loader(img_root=img, gt_root=gt, edge_root=ed,
                        batchsize=args.batchsize, multiscale=[320],
                        shuffle=True, num_workers=4, pin_memory=True)

    model = SECANet(args).cuda().train()
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cuda")
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)

    crit = SECALoss(lambda_edge=args.lambda_edge).cuda()
    opt = Adam(model.parameters(), lr=args.lr)
    sch = CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler("cuda")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    for ep in range(args.epochs):
        for x, y, e, _ in tqdm(loader, desc=f"Epoch {ep}", ncols=100):
            x, y, e = x.cuda(), y.cuda(), e.cuda()
            opt.zero_grad(set_to_none=True)
            with autocast("cuda"):
                out = model(x)
                s = out.get("S_logits", out.get("saliency_logits"))
                s = F.interpolate(s, size=y.shape[-2:], mode="bilinear", align_corners=False)
                el = out.get("E_logits_up", out.get("edge_logits_upsampled"))[0]
                el = F.interpolate(el, size=y.shape[-2:], mode="bilinear", align_corners=False)
                _, _, loss, *_ = crit(s, el, y, e)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()

        sch.step()
        torch.save({"epoch": ep, "model_state_dict": model.state_dict()},
                   os.path.join(args.ckpt_dir, f"epoch_{ep}.pth"))

if __name__ == "__main__":
    main()







