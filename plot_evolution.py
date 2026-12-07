"""mostra como a saída bruta de um clipe de validação muda ao longo do treino.
lê runs/saida_suja/dirty.pkl (gerado pelo run_dirty.py).
"""
import pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import labels as L
from decoding import collapse

SYM = "-" + L.ALPHABET
d = pickle.load(open("runs/saida_suja/dirty.pkl", "rb"))
snaps = d["val_snaps"]
word = sys.argv[1] if len(sys.argv) > 1 else "WILLIAM"
eps = sorted(snaps)
i = snaps[eps[0]]["refs"].index(word)  # mesmo clipe da pessoa2 em todas as épocas

lines = []
fig, axes = plt.subplots(len(eps), 1, figsize=(11, 1.15 * len(eps) + 0.6), sharex=True)
for ax, ep in zip(axes, eps):
    s = snaps[ep]
    n = int(s["lens"][i])
    p = np.exp(s["logits"][i, :n].astype(np.float32))
    p /= p.sum(-1, keepdims=True)
    path = "".join(SYM[k] for k in p.argmax(-1))
    lines.append(f"ép {ep:3d}  {path}  ->  {collapse(p.argmax(-1)) or '(vazio)'}")
    ax.imshow(p[:, 1:].T, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.plot(np.arange(n), (1 - p[:, 0]) * -6 + 31, color="#c2410c", lw=1)  # laranja = 1 - p(blank), desenhado embaixo
    ax.set_ylim(31.5, -0.5)
    ks = sorted({L.CHAR2ID[c] - 1 for c in word}); ax.set_yticks(ks); ax.set_yticklabels([L.ALPHABET[k] for k in ks], fontsize=6)
    ax.set_ylabel(f"ép {ep}", rotation=0, ha="right", va="center", fontsize=8, labelpad=12)
    ax.text(n + 0.5, 12, collapse(p.argmax(-1)) or "(vazio)", fontsize=8, va="center")
axes[0].set_title(f"Validação (pessoa2), {word}: posteriores das 26 letras ao longo do treino "
                  f"(azul = p alta; laranja = 1 − p(blank))", fontsize=9)
axes[-1].set_xlabel("quadro de saída")
fig.tight_layout(); fig.savefig(f"runs/saida_suja/evolucao_{word}.png", dpi=130)
print("\n".join(lines))
