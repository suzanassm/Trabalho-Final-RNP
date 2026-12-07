"""encoder transformer (no estilo do SPOTER) com saída CTC por quadro + uma cabeça auxiliar de palavra.

substitui o transformer.py, que é o de tradução de texto (usa nn.Embedding e não recebe coordenadas).

- entrada: 66 features por quadro (63 da forma da mão + 3 da velocidade do pulso)
- pos_encoding="learned": posição aprendida. dá erro se T > max_len em vez de cortar o clipe
- pos_encoding="rope": posição relativa, sem limite de T (pro tempo real). trocar = treinar de novo
- conv_kernel > 0 liga uma conv 1D antes da atenção (pra testar se ajuda)
- subsample: média de cada `subsample` quadros antes da atenção. com ~13 quadros por letra e
  quase tudo blank, a CTC demora pra sair da fase "só blank"; subamostrando ela sai bem antes
  e cada passo fica mais barato. a saída fica com ceil(T / subsample) quadros (ver out_lengths)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from labels import N_CLASSES

FEATURE_DIM = 66  # 63 + 3, igual ao PipelineConfig().feature_dim


class RotaryEmbedding(nn.Module):
    """RoPE: gira q e k por um ângulo que cresce com a posição, aí q_i·k_j só depende de i - j."""

    def __init__(self, d_head: int, base: float = 10000.0):
        super().__init__()
        assert d_head % 2 == 0
        self.register_buffer("inv_freq", 1.0 / base ** (torch.arange(0, d_head, 2).float() / d_head),
                             persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:  # x: (B, heads, T, d_head)
        T = x.size(-2)
        t = torch.arange(offset, offset + T, device=x.device, dtype=self.inv_freq.dtype)
        ang = torch.outer(t, self.inv_freq)  # (T, d_head/2)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)


class RoPEEncoderLayer(nn.Module):
    """camada pre-norm com atenção RoPE. recebe a máscara igual ao nn.TransformerEncoderLayer."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.h, self.dk = n_heads, d_model // n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.rope = RotaryEmbedding(self.dk)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)
        self.p_attn = dropout

    def forward(self, x, key_padding_mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        allowed = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                           dropout_p=self.p_attn if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ffn(self.ln2(x)))


class ConvStem(nn.Module):
    """conv 1D depthwise no tempo, com residual. ajuda a olhar os quadros vizinhos (ideia do Conformer)."""

    def __init__(self, d_model: int, kernel: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)

    def forward(self, h, mask):
        z = self.ln(h)
        if mask is not None:
            z = z.masked_fill(mask[..., None], 0.0)  # zera o padding pra ele não vazar pros quadros reais
        z = self.dw(z.transpose(1, 2)).transpose(1, 2)
        return h + self.pw(F.gelu(z))


class FingerspellingCTC(nn.Module):
    def __init__(self, input_dim: int = FEATURE_DIM, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 4, d_ff: int = 512, n_classes: int = N_CLASSES, n_words: int = 26,
                 max_len: int = 128, dropout: float = 0.2, pos_encoding: str = "learned",
                 conv_kernel: int = 0, subsample: int = 2):
        super().__init__()
        assert d_model % n_heads == 0 and subsample >= 1
        self.pos_encoding, self.max_len, self.subsample = pos_encoding, max_len, subsample
        self.max_out = -(-max_len // subsample)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.stem = ConvStem(d_model, conv_kernel) if conv_kernel else None
        if pos_encoding == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, self.max_out, d_model))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        elif pos_encoding == "rope":
            self.pos_embed = None
            self.layers = nn.ModuleList(RoPEEncoderLayer(d_model, n_heads, d_ff, dropout)
                                        for _ in range(n_layers))
        else:
            raise ValueError(pos_encoding)
        self.norm = nn.LayerNorm(d_model)
        self.ctc_head = nn.Linear(d_model, n_classes)  # 27 = 26 letras + blank
        self.word_head = nn.Linear(d_model, n_words)  # só pra ajudar no treino
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def out_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """tamanho da saída da CTC: ceil(T / subsample). é isso que vai pro ctc_loss."""
        return torch.div(input_lengths + self.subsample - 1, self.subsample, rounding_mode="floor")

    def _pool(self, h, mask):
        """média em blocos de `subsample` quadros, sem contar o padding."""
        s = self.subsample
        if s == 1:
            return h, mask
        B, T, D = h.shape
        Tp = -(-T // s) * s
        valid = torch.ones(B, T, device=h.device) if mask is None else (~mask).float()
        h = F.pad(h * valid[..., None], (0, 0, 0, Tp - T))
        valid = F.pad(valid, (0, Tp - T))
        num = h.view(B, Tp // s, s, D).sum(2)
        cnt = valid.view(B, Tp // s, s).sum(2)
        out_mask = cnt == 0
        return num / cnt.clamp(min=1.0)[..., None], (out_mask if mask is not None else None)

    def forward(self, x, key_padding_mask=None):
        """x: (B, T, 66). devolve os logits da CTC (B, ceil(T/subsample), 27) e os de palavra (B, n_words)."""
        B, T, _ = x.shape
        if self.pos_encoding == "learned" and T > self.max_len:  # não corto o clipe escondido: reamostrar antes ou usar RoPE
            raise ValueError(f"T={T} > max_len={self.max_len}: reamostre (fit_length) ou use RoPE")
        h = self.input_proj(x)
        if self.stem is not None:
            h = self.stem(h, key_padding_mask)
        h, key_padding_mask = self._pool(h, key_padding_mask)
        T = h.size(1)
        if self.pos_encoding == "learned":
            h = self.layers(h + self.pos_embed[:, :T], src_key_padding_mask=key_padding_mask)
        else:
            for layer in self.layers:
                h = layer(h, key_padding_mask)
        h = self.norm(h)
        frame_logits = self.ctc_head(h)  # (B, T, 27)
        if key_padding_mask is not None:
            m = (~key_padding_mask).unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            pooled = h.mean(1)
        return frame_logits, self.word_head(pooled)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
