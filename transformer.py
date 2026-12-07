# imports
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import math
import copy


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # tamanho de cada head

        # uma matriz grande d_model -> d_model em vez de uma por head: mesma conta,
        # mais rápido na GPU. depois divide entre as heads.
        self.W_q = nn.Linear(d_model, d_model)  # matrizes de pesos aprendidas
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        # shape depois do split_heads: [B, h, seq, d_k]
        # B = batch, h = nº de heads, seq = nº de tokens, d_k = d_model // num_heads

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
        Q [B, h, seq, d_k] x Kᵀ [B, h, d_k, seq] -> scores [B, h, seq, seq]
        """
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(
            self.d_k)  # multiplica Q por Kᵀ e divide pela raiz de d_k
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)  # -1e9 onde a máscara é 0 (some no softmax)
        attn_probs = torch.softmax(attn_scores, dim=-1)  # Aplica a softmax
        output = torch.matmul(attn_probs, V)  # Multiplica por V
        return output

    def split_heads(self, x):
        """[B, seq, d_model] -> [B, heads, seq, d_k]
        com a head no índice 1, o matmul roda em cada head separado.
        """
        batch_size, seq_length, d_model = x.size()
        return x.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)

    def combine_heads(self, x):
        """o inverso do split_heads: [B, heads, seq, d_k] -> [B, seq, d_model]"""
        batch_size, _, seq_length, d_k = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_length, self.d_model)

    def forward(self, Q, K, V, mask=None):
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        output = self.W_o(self.combine_heads(attn_output))
        # projeta -> divide em heads -> atenção em paralelo -> junta -> W_o.
        # o W_o mistura a informação das heads antes da próxima camada.
        return output


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)  # expande pra d_ff (xWᵀ + b)
        self.fc2 = nn.Linear(d_ff, d_model)  # volta pra d_model
        self.relu = nn.ReLU()

    def forward(self, x):
        """fc1 (d_model -> d_ff) -> ReLU -> fc2 (d_ff -> d_model).
        sem o ReLU, fc2(fc1(x)) viraria uma transformação linear só.
        """
        return self.fc2(self.relu(self.fc1(x)))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_length):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_seq_length,
                         d_model)  # matriz [max_seq_length, d_model]: uma linha por posição
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(
            1)  # vetor coluna [0, 1, ..., max_seq_length-1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(
                    math.log(10000.0) / d_model))  # frequência de cada dimensão
        # dimensões baixas mudam rápido com a posição, as altas mudam devagar.
        # só as rápidas não separam posições longe (o ciclo repete); só as lentas não separam vizinhas.
        # juntas, cada posição fica com uma "assinatura" única.

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))
        # register_buffer: guarda o pe no módulo, mas não é parâmetro (o otimizador não mexe).
        # vai junto pro device no .to(device).

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(
            d_model)  # normaliza cada vetor depois da atenção
        self.norm2 = nn.LayerNorm(d_model)  # depois da feed forward
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask, tgt_mask):
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_length, dropout):
        super(Transformer, self).__init__()
        self.encoder_embedding = nn.Embedding(src_vocab_size,
                                              d_model)  # embeddings aprendidos junto com o modelo
        # self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        # uso o mesmo embedding na entrada do encoder e do decoder (menos parâmetros)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length)

        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])

        self.fc = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def generate_mask(self, src, tgt):
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        tgt_mask = (tgt != 0).unsqueeze(1).unsqueeze(3)
        seq_length = tgt.size(1)
        nopeak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)).bool()
        tgt_mask = tgt_mask & nopeak_mask
        return src_mask, tgt_mask

    def forward(self, src, tgt):
        src_mask, tgt_mask = self.generate_mask(src, tgt)
        src_embedded = self.dropout(self.positional_encoding(self.encoder_embedding(src)))
        tgt_embedded = self.dropout(self.positional_encoding(self.encoder_embedding(tgt)))

        enc_output = src_embedded
        for enc_layer in self.encoder_layers:
            enc_output = enc_layer(enc_output, src_mask)

        dec_output = tgt_embedded
        for dec_layer in self.decoder_layers:
            dec_output = dec_layer(dec_output, enc_output, src_mask, tgt_mask)

        output = self.fc(dec_output)
        return output


