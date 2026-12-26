
import torch
from torch import nn, einsum
from torch.nn import functional as F
from einops import rearrange

from .module_util import Normalize, checkpoint, default, exists


class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = (
            GEGLU(dim, inner_dim)
            if glu else
            nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU())
        )
        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


def zero_module(module):
    for parameter in module.parameters():
        parameter.detach().zero_()
    return module


class CrossAttention(nn.Module):
    def __init__(
        self, query_dim, context_dim=None, heads=8,
        dim_head=64, dropout=0.0, semantic=False
    ):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads
        self.semantic = semantic

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

        if semantic:
            self.relevance_temperature = nn.Parameter(torch.tensor(5.0))
            self.relevance_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, context=None, mask=None):
        context = default(context, x)
        h = self.heads
        b = x.shape[0]

        q = rearrange(self.to_q(x), "b n (h d) -> (b h) n d", h=h)
        k = rearrange(self.to_k(context), "b n (h d) -> (b h) n d", h=h)
        v = rearrange(self.to_v(context), "b n (h d) -> (b h) n d", h=h)

        # Semantic-Guided Attention Modulation (SGAM) blends global and local semantic responses.
        if self.semantic:
            if context.shape[1] < 2:
                raise ValueError("Semantic attention requires global + patch tokens")

            if mask is not None:
                raise ValueError("Semantic attention currently expects unmasked CLIP tokens")

            local_logits = einsum(
                "b i d, b j d -> b i j",
                q.float(), k[:, 1:].float()
            ) * self.scale

            local_attn = torch.softmax(local_logits, dim=-1).to(v.dtype)
            local_out = einsum(
                "b i j, b j d -> b i d",
                local_attn, v[:, 1:]
            )

            q_n = F.normalize(q.float(), dim=-1, eps=1e-6)
            k_n = F.normalize(k.float(), dim=-1, eps=1e-6)

            relevance = einsum("b i d, b j d -> b i j", q_n, k_n)
            global_relevance = relevance[:, :, :1]
            local_relevance = relevance[:, :, 1:].amax(dim=-1, keepdim=True)

            temp = F.softplus(self.relevance_temperature)
            global_weight = torch.sigmoid(
                temp * (global_relevance - local_relevance)
                + self.relevance_bias
            ).to(v.dtype)

            out = (
                global_weight * v[:, :1]
                + (1.0 - global_weight) * local_out
            )

        else:
            q4 = rearrange(q, "(b h) n d -> b h n d", b=b, h=h)
            k4 = rearrange(k, "(b h) n d -> b h n d", b=b, h=h)
            v4 = rearrange(v, "(b h) n d -> b h n d", b=b, h=h)

            attn_mask = None
            if exists(mask):
                attn_mask = rearrange(mask, "b ... -> b (...)")
                attn_mask = attn_mask[:, None, None, :].bool()

            out = F.scaled_dot_product_attention(
                q4, k4, v4,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale
            )

            out = rearrange(out, "b h n d -> (b h) n d")

        out = rearrange(out, "(b h) n d -> b n (h d)", h=h)
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    def __init__(
        self, dim, n_heads, d_head, dropout=0.0,
        context_dim=None, gated_ff=True, checkpoint=True
    ):
        super().__init__()

        self.attn1 = CrossAttention(
            query_dim=dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
            semantic=False
        )

        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)

        self.attn2 = CrossAttention(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
            semantic=True
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None):
        return checkpoint(
            self._forward,
            (x, context),
            self.parameters(),
            self.checkpoint
        )

    def _forward(self, x, context=None):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class SpatialTransformer(nn.Module):
    def __init__(
        self, in_channels, n_heads, d_head, depth=1,
        dropout=0.0, context_dim=None
    ):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head

        self.norm = Normalize(in_channels)
        self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1)

        self.transformer_blocks = nn.ModuleList([
            BasicTransformerBlock(
                inner_dim, n_heads, d_head,
                dropout=dropout,
                context_dim=context_dim
            )
            for _ in range(depth)
        ])

        self.proj_out = zero_module(
            nn.Conv2d(inner_dim, in_channels, kernel_size=1)
        )

    def forward(self, x, context=None):
        b, c, h, w = x.shape
        x_in = x

        x = self.proj_in(self.norm(x))
        x = rearrange(x, "b c h w -> b (h w) c")

        for block in self.transformer_blocks:
            x = block(x, context=context)

        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w)
        return self.proj_out(x) + x_in
