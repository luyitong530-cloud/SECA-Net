import math
import os
from functools import partial
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from model.VisionTransformer import VisionTransformer


# -------------------------
# Generic blocks (keep neutral)
# -------------------------
class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv_bn = nn.Sequential(
            nn.Conv2d(in_planes, out_planes,
                      kernel_size=kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_planes)
        )

    def forward(self, x):
        return self.conv_bn(x)


class ConvUpsample(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=1):
        super().__init__()
        self.conv = BasicConv2d(in_channel, out_channel, kernel_size)

    def forward(self, x, target_size):
        if isinstance(target_size, list):
            if x.size()[2:] != target_size[2:]:
                x = self.conv(F.interpolate(x, size=target_size[2:], mode='bilinear', align_corners=True))
        else:
            if x.size()[2:] != target_size.size()[2:]:
                x = self.conv(F.interpolate(x, size=target_size.size()[2:], mode='bilinear', align_corners=True))
        return x


class PlainFPN(nn.Module):
    """
    Internal multi-scale maker used by TFR (Transformer Feature Reformatter).
    """
    def __init__(self, inchannel=768, outchannel=768):
        super().__init__()
        self.conv_down = BasicConv2d(inchannel, outchannel, kernel_size=3, stride=2, padding=1)
        self.conv_same = BasicConv2d(inchannel, outchannel, kernel_size=1, stride=1)
        self.up_x2 = ConvUpsample(inchannel, outchannel)
        self.up_x4 = ConvUpsample(inchannel, outchannel)

    def forward(self, x):
        b, c, h, w = x.shape
        f4 = self.conv_down(x)                      # downsample
        f3 = self.conv_same(x)                      # same scale
        f2 = self.up_x2(x, [b, c, 2 * h, 2 * w])    # upsample x2
        f1 = self.up_x4(x, [b, c, 4 * h, 4 * w])    # upsample x4
        return f1, f2, f3, f4


class Reduction(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.reduce = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, 3, padding=1),
            BasicConv2d(out_channel, out_channel, 3, padding=1)
        )

    def forward(self, x):
        return self.reduce(x)


# -------------------------
# LFI components (TFR/CFR + DALF/LHA)
# -------------------------
class TFR(nn.Module):
    """
    Transformer Feature Reformatter (TFR) in LFI.
    Takes ViT tokens [B, HW, C] -> 2D feature -> produce 4 scales.
    """
    def __init__(self, input_channel, output_channel):
        super().__init__()
        self.proj = BasicConv2d(input_channel, output_channel, kernel_size=1)
        self.fpn = PlainFPN(inchannel=output_channel, outchannel=output_channel)

    @staticmethod
    def tokens_to_2d(x):
        n, hw, c = x.shape
        h = w = int(math.sqrt(hw))
        x = x.transpose(1, 2).reshape(n, c, h, w)
        return x

    def forward(self, t_tokens):
        feat2d = self.proj(self.tokens_to_2d(t_tokens))
        t1, t2, t3, t4 = self.fpn(feat2d)
        return t1, t2, t3, t4


class CFR(nn.Module):
    """
    CNN Feature Reformatter (CFR) in LFI.
    Reduces ResNet stage channels to a unified channel dimension.
    """
    def __init__(self, channel):
        super().__init__()
        self.reduce_f1 = Reduction(256, channel)
        self.reduce_f2 = Reduction(512, channel)
        self.reduce_f3 = Reduction(1024, channel)
        self.reduce_f4 = Reduction(2048, channel)

    def forward(self, c1, c2, c3, c4):
        f1 = self.reduce_f1(c1)
        f2 = self.reduce_f2(c2)
        f3 = self.reduce_f3(c3)
        f4 = self.reduce_f4(c4)
        return f1, f2, f3, f4


class DALF(nn.Module):
    """
    Dynamic Attention-Aware Low-Level Fusion (DALF) in LFI.
    (Your original LowLevelInteraction.)
    """
    def __init__(self, channels: int):
        super().__init__()
        self.t_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.c_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)

    def forward(self, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_1 = self.t_proj(t)
        c_1 = self.c_proj(c)

        fused_sum = t_1 * c_1 + t_1 + c_1
        fq = self.q_proj(fused_sum)

        k = self.k_proj(t)
        v = self.v_proj(c)
        attn = torch.softmax(k * v, dim=1)
        weighted_fq = fq * attn

        return self.out_proj(torch.cat([fq, weighted_fq], dim=1))


class LHA(nn.Module):
    """
    Lightweight High-Level Aggregation (LHA) in LFI.
    (Your original HighLevelInteraction.)
    """
    def __init__(self, channels: int):
        super().__init__()
        self.t_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.c_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_1 = self.t_branch(t)
        c_1 = self.c_branch(c)
        fused = t_1 * c_1 + t_1 + c_1
        return self.out_proj(fused)


# -------------------------
# SAER components (MFP + ECE)
# -------------------------
class MFP(nn.Module):
    """
    Multi-scale Feature Preprocessing (MFP) in SAER.
    (Your original DepthwiseStem.)
    """
    def __init__(self, in_channel: int, out_channel: int = 32):
        super().__init__()
        self.reduce = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=True)
        self.dw_branches = nn.ModuleList([
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=d, dilation=d,
                      groups=out_channel, bias=True) for d in (1, 2, 3, 4)
        ])
        self.fuse = nn.Conv2d(out_channel * 4, out_channel, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduce(x)
        branches = [dw(x) for dw in self.dw_branches]
        return self.fuse(torch.cat(branches, dim=1))


class ASPP(nn.Module):
    def __init__(self, in_channel: int, out_channel: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=6, dilation=6, bias=True)
        self.conv3 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=12, dilation=12, bias=True)
        self.conv4 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=18, dilation=18, bias=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pool_proj = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=True)
        self.project = nn.Conv2d(out_channel * 5, out_channel, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        p = F.interpolate(self.pool_proj(self.pool(x)), size=size, mode='bilinear', align_corners=False)
        feats = [self.conv1(x), self.conv2(x), self.conv3(x), self.conv4(x), p]
        return self.project(torch.cat(feats, dim=1))


class SobelKernel(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        gy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        self.register_buffer('weight_x', gx.view(1, 1, 3, 3))
        self.register_buffer('weight_y', gy.view(1, 1, 3, 3))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_x = self.weight_x.expand(self.channels, -1, -1, -1)
        weight_y = self.weight_y.expand(self.channels, -1, -1, -1)
        grad_x = F.conv2d(x, weight_x, padding=1, groups=self.channels)
        grad_y = F.conv2d(x, weight_y, padding=1, groups=self.channels)
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)


class ECE(nn.Module):
    """
    Edge Calibration Enhancement (ECE) in SAER.
    (Your original EdgeFeatureCalibrator.)
    """
    def __init__(self, channels: int = 32):
        super().__init__()
        self.semantic_gate = nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=True)
        self.gradient_gate = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.edge_head = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.sobel = SobelKernel(channels)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        semantic_gate = torch.sigmoid(self.semantic_gate(torch.cat([x, prior], dim=1)))
        gradient_gate = torch.sigmoid(self.gradient_gate(self.sobel(x)))
        scale = 1 + self.alpha * semantic_gate + self.beta * gradient_gate
        calibrated = x * scale + x
        logits = self.edge_head(calibrated)
        prob = torch.sigmoid(logits)
        return calibrated, logits, prob


class SAER(nn.Module):
    """
    Semantic-Aware Edge Refinement (SAER) = MFP + ECE (+ top ASPP prior).
    (Your original EdgeBranch.)
    """
    def __init__(self, in_channels: List[int], edge_channels: int = 32):
        super().__init__()
        self.mfp_stems = nn.ModuleList([MFP(c, edge_channels) for c in in_channels])
        self.top_aspp = ASPP(edge_channels, edge_channels)
        self.ece_blocks = nn.ModuleList([ECE(edge_channels) for _ in range(3)])
        self.top_edge_head = nn.Conv2d(edge_channels, 1, kernel_size=1, bias=True)

    def forward(self, features: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        assert len(features) == 4
        e_feats = [stem(f) for stem, f in zip(self.mfp_stems, features)]   # MFP outputs
        e4 = self.top_aspp(e_feats[-1])                                     # top semantic edge prior
        e4_logits = self.top_edge_head(e4)
        e4_prob = torch.sigmoid(e4_logits)

        detached_e4 = e4.detach()

        edge_features: List[torch.Tensor] = []
        edge_logits: List[torch.Tensor] = []
        edge_probs: List[torch.Tensor] = []

        for i in range(3):
            prior = F.interpolate(detached_e4, size=e_feats[i].shape[2:], mode='bilinear', align_corners=False)
            calibrated, logits, prob = self.ece_blocks[i](e_feats[i], prior)
            edge_features.append(calibrated)
            edge_logits.append(logits)
            edge_probs.append(prob)

        edge_features.append(e4)
        edge_logits.append(e4_logits)
        edge_probs.append(e4_prob)

        return edge_features, edge_logits, edge_probs


# -------------------------
# ECFA decoder (cascaded cross-attention)
# -------------------------
class ECFAStage(nn.Module):
    def __init__(self, q_in: int, edge_in: int, fus_channels: int, attn_dim: int = 128, num_heads: int = 4):
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError('Attention dimension must be divisible by number of heads.')
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.q_proj = nn.Conv2d(q_in, attn_dim, kernel_size=1, bias=True)
        self.k_proj = nn.Conv2d(edge_in, attn_dim, kernel_size=1, bias=True)
        self.v_proj = nn.Conv2d(edge_in, attn_dim, kernel_size=1, bias=True)
        self.q_norm = nn.LayerNorm(attn_dim)
        self.k_norm = nn.LayerNorm(attn_dim)
        self.out_proj = nn.Sequential(
            nn.Conv2d(attn_dim + fus_channels, fus_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(fus_channels, fus_channels, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, q_src: torch.Tensor, edge_feat: torch.Tensor, fus_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = q_src.shape
        q = self.q_proj(q_src).flatten(2).transpose(1, 2)
        k = self.k_proj(edge_feat).flatten(2).transpose(1, 2)
        v = self.v_proj(edge_feat).flatten(2).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = q.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)
        y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(b, -1, h * w)
        y = y.transpose(1, 2).reshape(b, -1, h, w)

        fused = self.out_proj(torch.cat([y, fus_feat], dim=1))
        return fused, y


class ECFA(nn.Module):
    """
    Edge-guided Cross-Attention Feature Aggregation (ECFA) decoder.
    (Your original CascadedCrossAttention.)
    """
    def __init__(self, fus_channels: List[int], edge_channels: int = 32, attn_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.stages = nn.ModuleList([
            ECFAStage(fus_channels[3], edge_channels, fus_channels[3], attn_dim, num_heads),
            ECFAStage(fus_channels[3], edge_channels, fus_channels[2], attn_dim, num_heads),
            ECFAStage(fus_channels[2], edge_channels, fus_channels[1], attn_dim, num_heads),
            ECFAStage(fus_channels[1], edge_channels, fus_channels[0], attn_dim, num_heads),
        ])

    def forward(self, F_list: List[torch.Tensor], E_list: List[torch.Tensor]) -> List[torch.Tensor]:
        F1, F2, F3, F4 = F_list
        E1, E2, E3, E4 = E_list

        D4, _ = self.stages[0](F4, E4, F4)
        Q3 = F.interpolate(D4, size=F3.shape[2:], mode='bilinear', align_corners=False)

        D3, _ = self.stages[1](Q3, E3, F3)
        Q2 = F.interpolate(D3, size=F2.shape[2:], mode='bilinear', align_corners=False)

        D2, _ = self.stages[2](Q2, E2, F2)
        Q1 = F.interpolate(D2, size=F1.shape[2:], mode='bilinear', align_corners=False)

        D1, _ = self.stages[3](Q1, E1, F1)

        return [D1, D2, D3, D4]


# -------------------------
# SECA-Net (overall)
# -------------------------
class SECANet(nn.Module):
    def __init__(self, args):
        super().__init__()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Transformer encoder (ViT-Large style in your setting)
        embed_dim = 1024
        vit = VisionTransformer(
            img_size=224,
            patch_size=16,
            embed_dim=embed_dim,
            depth=24,
            num_heads=16,
            mlp_ratio=4,
            qkv_bias=True,
            num_classes=embed_dim,                 # output [B, HW, C]
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            fully_conn_output=False
        ).to(device)

        mae_path = getattr(args, 'mae_model_path', None)
        if mae_path and os.path.isfile(mae_path):
            print(f"Load pre-trained checkpoint from: {mae_path}")
            checkpoint = torch.load(mae_path, map_location=device)
            checkpoint_model = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
            vit.load_state_dict(checkpoint_model, strict=False)
        else:
            if mae_path:
                print(f"[Warning] MAE checkpoint not found at {mae_path}, using random initialization.")
            else:
                print("[Warning] No MAE checkpoint path provided, using random initialization.")

        self.transformer_encoder = vit

        # LFI: TFR/CFR + DALF/LHA
        channel = 32
        self.tfr = TFR(embed_dim, channel)
        self.cfr = CFR(channel)

        resnet_weights = None
        if hasattr(torchvision.models, 'ResNet50_Weights'):
            try:
                resnet_weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            except Exception:
                resnet_weights = None
        try:
            if resnet_weights is not None:
                self.cnn_encoder = torchvision.models.resnet50(weights=resnet_weights)
            else:
                self.cnn_encoder = torchvision.models.resnet50(pretrained=True)
        except Exception:
            print("[Warning] Could not load pretrained ResNet-50 weights, falling back to random initialization.")
            if resnet_weights is not None:
                self.cnn_encoder = torchvision.models.resnet50(weights=None)
            else:
                self.cnn_encoder = torchvision.models.resnet50(pretrained=False)
        self.cnn_encoder.to(device)

        # DALF for low-level (2 stages), LHA for high-level (2 stages)
        self.dalf_blocks = nn.ModuleList([DALF(channel) for _ in range(2)])
        self.lha_blocks = nn.ModuleList([LHA(channel) for _ in range(2)])

        # SAER (edge branch) and ECFA (decoder)
        self.saer = SAER([channel] * 4, edge_channels=channel)
        self.ecfa = ECFA([channel] * 4, edge_channels=channel)

        # Saliency prediction head
        self.saliency_predictor = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, 1, kernel_size=1, bias=True)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        image_size = x.size()[2:]  # original resolution (e.g., 320x320)

        # Transformer branch -> TFR -> {T1..T4}
        t_tokens = self.transformer_encoder(x)      # [B, HW, C]
        T1, T2, T3, T4 = self.tfr(t_tokens)

        # CNN branch (ResNet) -> CFR -> {C1..C4}
        res = self.cnn_encoder.conv1(x)
        res = self.cnn_encoder.bn1(res)
        res = self.cnn_encoder.relu(res)
        res = self.cnn_encoder.maxpool(res)

        c1 = self.cnn_encoder.layer1(res)
        c2 = self.cnn_encoder.layer2(c1)
        c3 = self.cnn_encoder.layer3(c2)
        c4 = self.cnn_encoder.layer4(c3)

        C1, C2, C3, C4 = self.cfr(c1, c2, c3, c4)

        # LFI: DALF (low) + LHA (high) -> fused features {F1..F4}
        F1 = self.dalf_blocks[0](T1, C1)
        F2 = self.dalf_blocks[1](T2, C2)
        F3 = self.lha_blocks[0](T3, C3)
        F4 = self.lha_blocks[1](T4, C4)
        F_list = [F1, F2, F3, F4]

        # SAER: edge features {E1..E4} + logits/probs at each scale
        E_list, E_logits_list, E_prob_list = self.saer(F_list)

        # ECFA: refined decoder features {D1..D4}
        D_list = self.ecfa(F_list, E_list)
        D1 = D_list[0]

        # Saliency output (logits at D1 scale; prob upsampled to input size)
        S_logits = self.saliency_predictor(D1)
        S = torch.sigmoid(F.interpolate(S_logits, size=image_size, mode='bilinear', align_corners=False))

        # Edge logits/probs upsampled to input size (for supervision/visualization)
        E_logits_up = [F.interpolate(l, size=image_size, mode='bilinear', align_corners=False) for l in E_logits_list]
        E_up = [torch.sigmoid(l) for l in E_logits_up]

        return {
            # paper-style naming
            'S_logits': S_logits,
            'S': S,
            'F_list': F_list,                  # fused interior features (after LFI)
            'E_list': E_list,                  # refined edge features (after SAER)
            'E_logits_list': E_logits_list,
            'E_prob_list': E_prob_list,
            'E_logits_up': E_logits_up,
            'E_up': E_up,
            'D_list': D_list,                  # ECFA outputs (top-down refined)
        }

