import torch
import torch.nn.functional as F
import timm.models.vision_transformer


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """Vision Transformer with (1) flexible resolution pos_embed resize
    and (2) optional global average pooling.
    """

    def __init__(self, global_pool: bool = False, fully_conn_output: bool = True, **kwargs):
        super().__init__(**kwargs)

        self.global_pool = global_pool
        self.fully_conn_output = fully_conn_output

        if self.global_pool:
            norm_layer = kwargs["norm_layer"]
            embed_dim = kwargs["embed_dim"]
            self.fc_norm = norm_layer(embed_dim)
            # remove original norm (timm ViT has self.norm by default)
            del self.norm

    @staticmethod
    def _infer_grid_size(num_patches: int) -> tuple[int, int]:
        side = int(num_patches ** 0.5)
        return side, side

    def _resize_pos_embed(self, pos_embed: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        """
        pos_embed: [1, 1 + N, C]  ->  [1, 1 + grid_h*grid_w, C]
        Keeps cls token embedding unchanged, interpolates patch embeddings.
        """
        cls_pe, patch_pe = pos_embed[:, :1], pos_embed[:, 1:]  # [1,1,C], [1,N,C]

        old_h, old_w = self._infer_grid_size(patch_pe.shape[1])
        patch_pe = patch_pe.reshape(1, old_h, old_w, -1).permute(0, 3, 1, 2)  # [1,C,H,W]

        patch_pe = F.interpolate(
            patch_pe, size=(grid_h, grid_w),
            mode="bilinear", align_corners=False
        )

        patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)  # [1,HW,C]
        return torch.cat((cls_pe, patch_pe), dim=1)

    def _get_pos_embed(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Return resized pos_embed aligned with current input resolution."""
        if self.pos_embed is None:
            return 0

        ph, pw = self.patch_embed.patch_size
        grid_h, grid_w = H // ph, W // pw
        return self._resize_pos_embed(self.pos_embed, grid_h, grid_w)

    def forward_features(self, x: torch.Tensor):
        """
        Returns:
          - fully_conn_output == False: [B, HW, C]   (token sequence without cls token)
          - fully_conn_output == True : [B, C]      (classification vector)
        """
        B, _, H, W = x.shape

        # keep timm patch_embed consistent for variable resolution
        if hasattr(self.patch_embed, "img_size"):
            self.patch_embed.img_size = (H, W)

        tokens = self.patch_embed(x)  # [B, HW, C]
        pos_embed = self._get_pos_embed(tokens, H, W)

        cls = self.cls_token.expand(B, -1, -1)      # [B,1,C]
        x = torch.cat((cls, tokens), dim=1)         # [B,1+HW,C]
        x = self.pos_drop(x + pos_embed)

        for blk in self.blocks:
            x = blk(x)

        # sequence output for dense tasks (e.g., SOD)
        if not self.fully_conn_output:
            return x[:, 1:, :]

        # classification-style output
        if self.global_pool:
            feat = x[:, 1:, :].mean(dim=1)
            return self.fc_norm(feat)

        x = self.norm(x)
        return x[:, 0]

