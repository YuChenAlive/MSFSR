# -----------------------------------------------------------------------------------
# Swin2SR: SwinV2 Transformer for Compressed Image Super-Resolution and Restoration, https://arxiv.org/abs/2209.11345
# Written by Conde and Choi et al.
# -----------------------------------------------------------------------------------

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath, to_2tuple, trunc_normal_

# =========================
# BSConv + Multi-Scale Parallel Conv (MSPConv) for shallow stem
# =========================

class BSConvU(nn.Module):
    """
    Blueprint Separable Convolution (practical variant):
      1) Pointwise 1x1 conv: in_ch -> out_ch
      2) Depthwise kxk conv: out_ch -> out_ch (groups=out_ch)
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dilation=1, bias=True):
        super().__init__()
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.dw = nn.Conv2d(
            out_ch, out_ch,
            kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
            groups=out_ch, bias=bias
        )

    def forward(self, x):
        x = self.pw(x)
        x = self.dw(x)
        return x


class MSPConvShallowStem(nn.Module):
    """
    4-branch multi-scale parallel conv stem.
    固定配置：
      - branch kernels: (1,3,5,7)
      - branch_mode: 'full'
      - use_bsconv: True（使用 BSConvU）
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernels=(1, 3, 5, 7),  # 保留 1,3,5,7 四支
        use_fuse: bool = True,
        bias: bool = True,
    ):
        super().__init__()

        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernels = kernels
        self.use_fuse = use_fuse

        def make_layer(ic, oc, k):
            pad = k // 2
            # 固定为 BSConvU
            return BSConvU(ic, oc, kernel_size=k, padding=pad, bias=bias)

        # 固定为 "full" 模式：每个分支输出 out_ch，concat -> (3*out_ch)，再 1x1 fuse -> out_ch
        branches = []
        for k in kernels:
            branches.append(make_layer(in_ch, out_ch, k))
        self.branches = nn.ModuleList(branches)
        fuse_in = out_ch * len(kernels)

        self.fuse = nn.Conv2d(fuse_in, out_ch, kernel_size=1, stride=1, padding=0, bias=bias) \
            if use_fuse else nn.Identity()

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        x = torch.cat(feats, dim=1)
        x = self.fuse(x)
        return x

# -----------------------------------------------------------------------------------
# Swin2SR: SwinV2 Transformer for Compressed Image Super-Resolution and Restoration, https://arxiv.org/abs/2209.11345
# Written by Conde and Choi et al.
# -----------------------------------------------------------------------------------

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
        pretrained_window_size (tuple[int]): The height and width of the window in pre-training.
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.,
                 pretrained_window_size=[0, 0]):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))

        # get relative_coords_table
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
            torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # cosine attention
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale, max=torch.log(torch.tensor(1. / 0.01)).to(self.logit_scale.device)).exp()
        attn = attn * logit_scale

        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, ' \
               f'pretrained_window_size={self.pretrained_window_size}, num_heads={self.num_heads}'

    def flops(self, N):
        # calculate flops for 1 window with token length of N
        flops = 0
        # qkv = self.qkv(x)
        flops += N * self.dim * 3 * self.dim
        # attn = (q @ k.transpose(-2, -1))
        flops += self.num_heads * N * (self.dim // self.num_heads) * N
        #  x = (attn @ v)
        flops += self.num_heads * N * N * (self.dim // self.num_heads)
        # x = self.proj(x)
        flops += N * self.dim * self.dim
        return flops

class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.
    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        pretrained_window_size (int): Window size in pre-training.
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window-size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size))

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            attn_mask = self.calculate_mask(self.input_resolution)
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)
        
    def calculate_mask(self, x_size):
        # calculate attention mask for SW-MSA
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask        

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        #assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA (to be compatible for testing on images whose shapes are the multiple of window size
        if self.input_resolution == x_size:
            attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C
        else:
            attn_windows = self.attn(x_windows, mask=self.calculate_mask(x_size).to(x.device))
            
        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(self.norm1(x))

        # FFN
        x = x + self.drop_path(self.norm2(self.mlp(x)))

        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.
    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.reduction(x)
        x = self.norm(x)

        return x

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"

    def flops(self):
        H, W = self.input_resolution
        flops = (H // 2) * (W // 2) * 4 * self.dim * 2 * self.dim
        flops += H * W * self.dim // 2
        return flops    

class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.
    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        pretrained_window_size (int): Window size in pre-training.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
             mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
             drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
             img_size=224, patch_size=4, resi_connection='1conv', pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.pretrained_window_size = pretrained_window_size

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 pretrained_window_size=pretrained_window_size)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        H, W = x_size
        for i, blk in enumerate(self.blocks):
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size)
            else:
                x = blk(x, x_size)

        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        # 这里暂不显式加 CoordAtt 的 FLOPs，保留与原版对比的一致性
        return flops

    def _init_respostnorm(self):
        for blk in self.blocks:
            nn.init.constant_(blk.norm1.bias, 0)
            nn.init.constant_(blk.norm1.weight, 0)
            nn.init.constant_(blk.norm2.bias, 0)
            nn.init.constant_(blk.norm2.weight, 0)
            
class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding
    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        # assert H == self.img_size[0] and W == self.img_size[1],
        #     f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops           

class RSTB(nn.Module):
    """Residual Swin Transformer Block (RSTB).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        img_size: Input image size.
        patch_size: Patch size.
        resi_connection: The convolutional block before residual connection.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 img_size=224, patch_size=4, resi_connection='1conv'):
        super(RSTB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop, attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1)
            )

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=dim, embed_dim=dim,
            norm_layer=None
        )

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=dim, embed_dim=dim,
            norm_layer=None
        )

    def forward(self, x, x_size):
        # x: (B, L, C) tokens
        res = self.residual_group(x, x_size)          # (B, L, C)
        x_img = self.patch_unembed(res, x_size)       # (B, C, H, W)
        x_img = self.conv(x_img)                      # (B, C, H, W)

        x_tokens = self.patch_embed(x_img)            # (B, L, C)
        return x_tokens + x

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        H, W = self.input_resolution
        flops += H * W * self.dim * self.dim * 9
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()
        return flops

# 新增：多尺度膨胀卷积上下文块 MSDCBlock
class MSDCBlock(nn.Module):
    """Multi-Scale Dilated Context Block"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = channels // reduction
        # 三个不同膨胀率的卷积分支
        self.branch1 = nn.Conv2d(channels, mid, 3, 1, 1, dilation=1)
        self.branch2 = nn.Conv2d(channels, mid, 3, 1, 3, dilation=3)
        self.branch3 = nn.Conv2d(channels, mid, 3, 1, 5, dilation=5)
        # 融合 & 通道恢复
        self.fuse = nn.Conv2d(mid * 3, channels, 1, 1, 0)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        b1 = self.act(self.branch1(x))
        b2 = self.act(self.branch2(x))
        b3 = self.act(self.branch3(x))
        out = torch.cat([b1, b2, b3], dim=1)
        out = self.fuse(out)
        return x + out  # 残差连接

class PatchUnEmbed(nn.Module):
    r""" Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])  # B Ph*Pw C
        return x

    def flops(self):
        flops = 0
        return flops


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)
        
class Upsample_hf(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample_hf, self).__init__(*m)        


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """

    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.num_feat * 3 * 9
        return flops
     
# ------------------ 新增：FFC（频域分支）实现 ------------------
class SpectralTransform(nn.Module):
    """Light spectral transform: rFFT -> 1x1 conv on (real, imag) -> iFFT."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1x1 = nn.Conv2d(channels * 2, channels * 2, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        X = torch.fft.rfft2(x, norm="ortho")  # (B, C, H, Wf) complex
        real = X.real
        imag = X.imag
        feat = torch.cat([real, imag], dim=1)          # (B, 2C, H, Wf)
        feat = self.conv1x1(feat)                      # (B, 2C, H, Wf)
        real2, imag2 = torch.chunk(feat, 2, dim=1)     # (B, C, H, Wf)
        X2 = torch.complex(real2, imag2)
        y = torch.fft.irfft2(X2, s=(H, W), norm="ortho")  # (B, C, H, W)
        return y


class FFCResBlock(nn.Module):
    """
    Safe FFC block:
    - split channels into local/global
    - local: 3x3 conv
    - global: spectral transform
    - fuse + residual gate alpha (init ~ 0)
    """
    def __init__(self, channels: int, ratio_g: float = 0.25, alpha_init: float = 0.0):
        super().__init__()
        assert 0.0 <= ratio_g < 1.0
        cg = max(1, int(round(channels * ratio_g)))
        cl = channels - cg
        self.cl, self.cg = cl, cg

        self.l2l = nn.Conv2d(cl, cl, 1) if cl > 0 else None
        self.l2g = nn.Conv2d(cl, cg, 1) if (cl > 0 and cg > 0) else None
        self.g2l = nn.Conv2d(cg, cl, 1) if (cg > 0 and cl > 0) else None
        self.g2g = nn.Conv2d(cg, cg, 1) if cg > 0 else None

        self.local_conv = nn.Conv2d(cl, cl, kernel_size=3, stride=1, padding=1) if cl > 0 else None
        self.global_spec = SpectralTransform(cg) if cg > 0 else None

        self.fuse = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)

        # residual gate scalar
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        if self.cg == 0:
            out = self.fuse(x)
            return x + self.alpha * out
        if self.cl == 0:
            g = self.global_spec(x)
            out = self.fuse(g)
            return x + self.alpha * out

        xl, xg = torch.split(x, [self.cl, self.cg], dim=1)

        yl = (self.l2l(xl) if self.l2l is not None else 0.0) + (self.g2l(xg) if self.g2l is not None else 0.0)
        yg = (self.g2g(xg) if self.g2g is not None else 0.0) + (self.l2g(xl) if self.l2g is not None else 0.0)

        yl = self.local_conv(yl) if self.local_conv is not None else yl
        yg = self.global_spec(yg) if self.global_spec is not None else yg

        y = torch.cat([yl, yg], dim=1)
        y = self.fuse(y)
        return x + self.alpha * y
# -------------------------------------------------------------------

# =========================
# Channel-level MoE fusion at scale switch points (方案A)
# =========================
class ChannelMoEFusion(nn.Module):
    """
    Channel-level MoE between two experts (prev, cur).
    prev, cur: (B, L, C)
    """
    def __init__(self, dim: int, hidden_ratio: float = 0.25, alpha_init: float = 0.0):
        super().__init__()
        hidden = max(8, int(dim * hidden_ratio))
        self.fc1 = nn.Linear(dim * 2, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim * 2)  # (B, 2C)
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

        # identity-friendly init: logits≈0 -> softmax≈(0.5,0.5); alpha_init=0 -> out==cur
        nn.init.constant_(self.fc2.weight, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

        # --- 改进A：prev 仅作为“加性补充”，用轻量投影并做零初始化以保证初始稳定 ---
        self.prev_proj = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.prev_proj.weight)
        nn.init.zeros_(self.prev_proj.bias)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        v_prev = prev.mean(dim=1)  # (B, C)
        v_cur = cur.mean(dim=1)    # (B, C)

        h = torch.cat([v_prev, v_cur], dim=-1)          # (B, 2C)
        logits = self.fc2(self.act(self.fc1(h)))        # (B, 2C)
        logits = logits.view(logits.size(0), 2, -1)     # (B, 2, C)

        w = torch.softmax(logits, dim=1)                # over experts

        # cache stats
        self.last_w_mean = w.mean(dim=(0, 2)).detach()
        self.last_alpha = self.alpha.detach()

        # --- 改进A：加性补充式融合（永远以 cur 为主干，不再做回退式 mixture）---
        w_prev = w[:, 0].unsqueeze(1)        # (B, 1, C)
        prev_add = self.prev_proj(prev)      # (B, L, C)  (初始为 0)
        return cur + self.alpha * (w_prev * prev_add)

class MSFSR(nn.Module):
    r""" MSFSR
        A PyTorch impl of : `MSFSR: Multi-Scale Feature Spectral Restoration for Compressed Image Super-Resolution and Restoration`.

    Args:
        img_size (int | tuple(int)): Input image size. Default 64
        patch_size (int | tuple(int)): Patch size. Default: 1
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        upscale: Upscale factor. 2/3/4/8 for image SR, 1 for denoising and compress artifact reduction
        img_range: Image range. 1. or 255.
        upsampler: The reconstruction reconstruction module. 'pixelshuffle'/'pixelshuffledirect'/'nearest+conv'/None
        resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
    """

    def __init__(self, img_size=64, patch_size=1, in_chans=3,
                 embed_dim=96, depths=[6, 6, 6, 6], num_heads=[6, 6, 6, 6],
                 window_size=7, mlp_ratio=4., qkv_bias=True, 
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, upscale=2, img_range=1., upsampler='', resi_connection='1conv',
                 use_msdc=False, msdc_reduction=4,
                 use_ffc=False, ffc_ratio_g=0.25, ffc_alpha_init=0.0,
                 use_ffb_tail: bool = False,
                 replace_conv_layers=None,
                 replace_conv_use_bn: bool = True,
                 use_mspconv_shallow: bool = False,
                 use_channel_moe: bool = False,
                 use_resi_agg: bool = False,
                 **kwargs):
        super(MSFSR, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        # ...existing mean init...
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        # keep original value for now (may be int or list)
        self.window_size = window_size

        # ---- 初始化来自参数的开关/超参，避免后续访问 self.xxx 时出现 AttributeError ----
        # self.use_token_ca = use_token_ca
        # self.token_ca_reduction = token_ca_reduction
        # self.token_ca_interval = token_ca_interval

        # MSDC 相关开关与参数
        self.use_msdc = use_msdc
        self.msdc_reduction = msdc_reduction

        # 浅层 MSPConv 配置（默认关闭，不影响原有行为）
        self.use_mspconv_shallow = use_mspconv_shallow

        # --- FFC / FFB 相关初始化 ---
        self.use_ffc = use_ffc
        self.ffc_ratio_g = ffc_ratio_g
        self.ffc_alpha_init = ffc_alpha_init

        # FFB-tail：仅开关可配，BN 与 kernel size 固定
        self.use_ffb_tail = use_ffb_tail

        # 任意 RSTB conv -> FFB：只保留层选择数组
        self.replace_conv_layers = replace_conv_layers
        self.replace_conv_use_bn = replace_conv_use_bn

        ################################### 1, shallow feature extraction ###################################
        if getattr(self, "use_mspconv_shallow", False) and self.use_mspconv_shallow:
            # 固定为：1/3/5/7 并行多尺度 + BSConvU + full 融合
            self.conv_first = MSPConvShallowStem(
                in_ch=num_in_ch,
                out_ch=embed_dim,
                kernels=(1, 3, 5, 7),
                use_fuse=True,
                bias=True,
            )
            # 避免与原有浅层 MSDC-Embedding 叠加，确保是“替换”而非“叠加”
            self.use_msdc_shallow = False
        else:
            self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        ################################### 2, deep feature extraction ######################################
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # ---- Group Conv-Resi Aggregation (optional) ----
        # 复用 RSTB 的范式：tokens -> unembed -> conv -> embed -> residual add
        # 注意：使用 norm_layer=None 的 embed/unembed，避免与主干 patch_norm 重复归一化
        self.use_resi_agg = use_resi_agg
        if self.use_resi_agg:
            assert self.num_layers >= 2, "use_resi_agg requires num_layers >= 2"
            split = self.num_layers // 2
            self.agg_indices = [split - 1, self.num_layers - 1]
            self.agg_convs = nn.ModuleList([
                nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
                nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            ])
            self.agg_patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
                norm_layer=None
            )
            self.agg_patch_unembed = PatchUnEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
                norm_layer=None
            )
        else:
            self.agg_indices = []
            self.agg_convs = None
            self.agg_patch_embed = None
            self.agg_patch_unembed = None

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # ---- 解析 window_size（支持 int 或 list），并设置 self.window_size_list 与 self.window_size=max ----
        self.num_layers = len(depths)
        if isinstance(self.window_size, (list, tuple)):
            assert len(self.window_size) == self.num_layers, \
                f"window_size list length ({len(self.window_size)}) must match num_layers ({self.num_layers})"
            self.window_size_list = list(self.window_size)
        else:
            self.window_size_list = [int(self.window_size)] * self.num_layers
        self.window_size = max(self.window_size_list)

        # --- 方案A：尺度切换点 Channel-MoE ---
        self.use_channel_moe = use_channel_moe
        if self.use_channel_moe:
            self.channel_moe_indices = [
                i for i in range(1, self.num_layers)
                if self.window_size_list[i] != self.window_size_list[i - 1]
            ]
            self.channel_moe_fusers = nn.ModuleDict({
                str(i): ChannelMoEFusion(dim=self.embed_dim, hidden_ratio=0.25, alpha_init=0.01)
                for i in self.channel_moe_indices
            })
        else:
            self.channel_moe_indices = []
            self.channel_moe_fusers = nn.ModuleDict()

        # runtime-only stats switch (recommended: enable only during testing)
        self.collect_moe_stats = False
        self._last_moe_stats = None

        # 如果配置了 replace_conv_layers，则长度必须与 RSTB 数量一致
        if self.replace_conv_layers is not None:
            assert len(self.replace_conv_layers) == self.num_layers, \
                f"len(replace_conv_layers)={len(self.replace_conv_layers)} must equal num_layers={self.num_layers}"

        # build Residual Swin Transformer blocks (RSTB)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            w = self.window_size_list[i_layer]
            layer = RSTB(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=w,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
            )

            # 若配置为 1，则将该 RSTB 的 conv 替换为 FFB（BN=True, k=3 固定）
            if self.replace_conv_layers is not None and self.replace_conv_layers[i_layer]:
                layer.conv = FFB(
                    channels=embed_dim,
                    use_bn=self.replace_conv_use_bn,
                )

            self.layers.append(layer)


        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # 实例化 MSDC 模块（尾部可独立开关）
        if self.use_msdc:
            # 尾部 MSDC（你之前使用的那个位置）
            self.msdc_tail = MSDCBlock(self.embed_dim, reduction=self.msdc_reduction)

        #####################################################################################################
        ################################ 3, high quality image reconstruction ################################
        # 只保留 pixelshuffle 分支
        self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                  nn.LeakyReLU(inplace=True))
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        # --- 在低分辨率 64 通道重建分支实例化 FFC（如果开启） ---
        if self.use_ffc:
            self.ffc = FFCResBlock(channels=num_feat, ratio_g=self.ffc_ratio_g, alpha_init=self.ffc_alpha_init)
        else:
            self.ffc = None

        # --- 在 embed_dim 级别实例化 FFB-tail（如果开启） ---
        if self.use_ffb_tail:
            # 按当前注释：BN=True 且 freq_kernel=3 固定，避免引用未定义属性
            self.ffb_tail = FFB(
                channels=self.embed_dim,
            )
        else:
            self.ffb_tail = None

        # 替换为 FFB 的 RSTB 层数（空列表或全 0 列表表示不替换）
        if self.replace_conv_layers is not None:
            assert len(self.replace_conv_layers) == self.num_layers, \
                f"len(replace_conv_layers)={len(self.replace_conv_layers)} must equal num_layers={self.num_layers}"

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    # 将 check_image_size 使用的窗口改为 self.window_size（已设为 max）
    def check_image_size(self, x):
        _, _, h, w = x.size()
        win = self.window_size
        mod_pad_h = (win - h % win) % win
        mod_pad_w = (win - w % win) % win
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        if getattr(self, "collect_moe_stats", False):
            self._last_moe_stats = []

        for i, layer in enumerate(self.layers):
            prev = x
            x = layer(x, x_size)

            if self.use_channel_moe and (str(i) in self.channel_moe_fusers):
                fuser = self.channel_moe_fusers[str(i)]
                x = fuser(prev, x)

                if getattr(self, "collect_moe_stats", False):
                    w_mean = getattr(fuser, "last_w_mean", None)
                    alpha_t = getattr(fuser, "last_alpha", None)
                    w_prev = float(w_mean[0].detach().float().cpu().item()) if w_mean is not None else float("nan")
                    w_cur = float(w_mean[1].detach().float().cpu().item()) if w_mean is not None else float("nan")
                    alpha = float(alpha_t.detach().float().cpu().item()) if alpha_t is not None else float("nan")
                    self._last_moe_stats.append({
                        "layer": int(i),
                        "ws_prev": int(self.window_size_list[i - 1]),
                        "ws_cur": int(self.window_size_list[i]),
                        "w_prev": w_prev,
                        "w_cur": w_cur,
                        "alpha": alpha,
                    })

            # ---- Conv-Resi aggregation after group end ----
            if getattr(self, "use_resi_agg", False) and self.use_resi_agg and (i in self.agg_indices):
                k = 0 if i == self.agg_indices[0] else 1
                x_img = self.agg_patch_unembed(x, x_size)   # tokens -> (B,C,H,W)
                x_img = self.agg_convs[k](x_img)            # 3x3 conv
                x = self.agg_patch_embed(x_img) + x         # embed -> residual add

        x = self.norm(x)  # B L C
        x = self.patch_unembed(x, x_size)
        return x
       

    def forward(self, x):
        # 普通前向（不使用 AMP/autocast）
        # 注意：若以后需要混合精度，请在训练封装层使用 autocast + GradScaler
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        # 统一：浅层特征
        x_shallow = self.conv_first(x)

        # 方案一：（浅层 MSDC-Embedding 已移除） 

        # 只保留 pixelshuffle 分支
        x = x_shallow
        x = self.conv_after_body(self.forward_features(x)) + x
        if getattr(self, "use_msdc", False) and self.use_msdc:
            x = self.msdc_tail(x)

        # 插入 FFB-tail（embed_dim 级别）: 在 conv_before_upsample 之前
        if getattr(self, "ffb_tail", None) is not None:
            x = self.ffb_tail(x)

        x = self.conv_before_upsample(x)

        # ---- 插入 FFC（低分辨率 64 通道） ----
        if getattr(self, "ffc", None) is not None:
            x = self.ffc(x)

        x = self.conv_last(self.upsample(x))

        x = x / self.img_range + self.mean
        return x[:, :, :H * self.upscale, :W * self.upscale]

    def flops(self):
        flops = 0
        H, W = self.patches_resolution
        flops += H * W * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += H * W * 3 * self.embed_dim * self.embed_dim
        flops += self.upsample.flops()
        return flops


# ------------------ 新增：SpectralTransformFFB 与 FFB ------------------
class SpectralTransformFFB(nn.Module):
    """SwinFR-style spectral transform.

    rFFT2 -> concat(real, imag) -> conv(kxk) + (optional BN) + act -> split -> iFFT2
    Note: freq_kernel is fixed to 1.
    """
    def __init__(self, channels: int, use_bn: bool = True):
        super().__init__()
        freq_kernel = 1
        padding = freq_kernel // 2
        self.conv = nn.Conv2d(channels * 2, channels * 2, kernel_size=freq_kernel, padding=padding)
        self.bn = nn.BatchNorm2d(channels * 2) if use_bn else None
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        X = torch.fft.rfft2(x, norm="ortho")      # (B, C, H, Wf) complex
        feat = torch.cat([X.real, X.imag], dim=1) # (B, 2C, H, Wf)

        feat = self.conv(feat)
        if self.bn is not None:
            feat = self.bn(feat)
        feat = self.act(feat)

        real, imag = torch.chunk(feat, 2, dim=1)
        X2 = torch.complex(real, imag)
        y = torch.fft.irfft2(X2, s=(H, W), norm="ortho")  # (B, C, H, W)
        return y


class FFB(nn.Module):
    """FFB (Fast Fourier Block) for SR.

    - local: two 3x3 convs + (optional BN) with ReLU
    - global: 3x3 -> SpectralTransformFFB -> (optional BN) -> ReLU -> 1x1
    - merge: concat(local, global) -> 1x1 -> residual add
    Note: freq_kernel is fixed to 1.
    """

    def __init__(self, channels: int, use_bn: bool = True):
        super().__init__()
        self.use_bn = use_bn

        # local branch (2 convs)
        self.l1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.l2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.lbn1 = nn.BatchNorm2d(channels) if use_bn else None
        self.lbn2 = nn.BatchNorm2d(channels) if use_bn else None
        self.lact = nn.ReLU(inplace=True)

        # global branch
        self.g0 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.gpre = nn.ReLU(inplace=True)
        self.spec = SpectralTransformFFB(channels, use_bn=use_bn)
        self.gbn = nn.BatchNorm2d(channels) if use_bn else None
        self.gact = nn.ReLU(inplace=True)
        self.g1 = nn.Conv2d(channels, channels,  1, 1, 0)

        # merge
        self.merge = nn.Conv2d(channels * 2, channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # local
        l = self.l1(x)
        if self.lbn1 is not None:
            l = self.lbn1(l)
        l = self.lact(l)

        l = self.l2(l)
        if self.lbn2 is not None:
            l = self.lbn2(l)
        l = self.lact(l)

        # global
        g = self.g0(x)
        g = self.gpre(g) 
        g = self.spec(g)
        if self.gbn is not None:
            g = self.gbn(g)
        g = self.gact(g)
        g = self.g1(g)

        # merge + residual (直接相加，无可学习缩放)
        y = self.merge(torch.cat([l, g], dim=1))
        return x + y
# -------------------------------------------------------------------

if __name__ == '__main__':
    upscale = 4
    window_size = 8
    height = (1024 // upscale // window_size + 1) * window_size
    width = (720 // upscale // window_size + 1) * window_size
    model = MSFSR(upscale=2, img_size=(height, width),
                   window_size=window_size, img_range=1., depths=[6, 6, 6, 6],
                   embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2, upsampler='pixelshuffledirect')
    print(model)
    print(height, width, model.flops() / 1e9)

    x = torch.randn((1, 3, height, width))
    x = model(x)
    print(x.shape)
