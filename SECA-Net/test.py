import argparse, os, time, numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from evaluate.data import TestDataset
from eval.evaluator import EvalDataset, Eval_thread

try:
    from model.SECANet import SECANet
except Exception:
    from model.EMSDIFNet import EMSDIFNet as SECANet


def save_gray(t, path):
    a = np.clip(t.squeeze().detach().cpu().numpy(), 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--testsize", type=int, default=320)
    p.add_argument("--ckpt_path", type=str, default="./models/checkpoint/epoch_20.pth")
    p.add_argument("--dataset_root", type=str, default="./data/TestDatasets")
    p.add_argument("--datasets", nargs="+", default=["ECSSD", "HKU-IS", "PASCAL-S", "DUTS-OMRON", "DUTS-TE"])
    p.add_argument("--save_root", type=str, default="saliency_preds")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SECANet(args).to(device).eval()
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)

    ep = args.ckpt_path.split("epoch_")[-1].split(".")[0]

    for d in args.datasets:
        if d == "DUTS-OMRON":
            ip, gp = f"{args.dataset_root}/DUTS-OMRON/Img", f"{args.dataset_root}/DUTS-OMRON/GT"
        elif d == "DUTS-TE":
            ip, gp = f"{args.dataset_root}/DUTS-TE/DUTS-TE-Image", f"{args.dataset_root}/DUTS-TE/DUTS-TE-Mask"
        elif d == "ECSSD":
            ip, gp = f"{args.dataset_root}/ECSSD/Imgs", f"{args.dataset_root}/ECSSD/GT"
        elif d == "HKU-IS":
            ip, gp = f"{args.dataset_root}/HKU-IS/imgs", f"{args.dataset_root}/HKU-IS/GT"
        elif d == "PASCAL-S":
            ip, gp = f"{args.dataset_root}/PASCAL-S/images", f"{args.dataset_root}/PASCAL-S/groundtruth"
        else:
            raise ValueError(d)

        testset = TestDataset(ip, gp, args.testsize, d)
        out_dir = os.path.join(args.save_root, f"epoch_{ep}", d, "S")
        os.makedirs(out_dir, exist_ok=True)

        t0 = time.time()
        for _ in tqdm(range(len(testset)), desc=f"Infer {d}", ncols=100):
            x, gt, _, name = testset.load_data()
            if x is None: continue
            x = x.to(device)
            H, W = np.asarray(gt).shape
            out = model(x)
            S = out.get("S", out.get("saliency"))
            S = F.interpolate(S, size=(H, W), mode="bilinear", align_corners=False)
            save_gray(S, os.path.join(out_dir, name))
        print(f"{d}: { (time.time()-t0)/max(1,len(testset)):.4f}s/img")

        ev = Eval_thread(loader=EvalDataset(out_dir, gp),
                         method=f"epoch_{ep}", dataset=d, cuda=(device=="cuda"))
        r = ev.run()
        print(d, r)

if __name__ == "__main__":
    main()







