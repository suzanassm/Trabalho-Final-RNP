"""figuras de antes e depois da normalização, sem argumentos.

deixe na mesma pasta do preprocessing.py e aperte Run. os PNGs saem na raiz do projeto.

  FIGURA = 1 -> um clipe passando por cada etapa do pipeline
  FIGURA = 2 -> mesma palavra, duas pessoas: antes e depois
  FIGURA = 3 -> posição do pulso e escala ao longo do tempo + números
"""

FIGURA = 1

PASTA_SAIDA = "data/vidios_surdos_palavras_processed"  # onde está o manifest.csv
CLIPE = None  # None = primeiro do manifest, ou um clip_id ("pessoa1__1__pessoa1video1-01")
PALAVRA_FIG2 = None  # None = primeira palavra com 2 pessoas

# ==========================================================================

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import preprocessing as P
except ImportError:
    sys.exit("coloque este arquivo na mesma pasta que o preprocessing.py")

_PRECISA = ["interpolate_gaps", "trim_to_active_segment", "normalize_sequence",
            "temporal_resample", "augment", "read_manifest", "NormConfig",
            "AugmentConfig", "PipelineConfig", "HAND_BONES", "WRIST"]
_falta = [n for n in _PRECISA if not hasattr(P, n)]
if _falta:
    sys.exit(f"seu preprocessing.py nao tem: {_falta} — use a versao mais recente")


def achar_raiz() -> Path:
    for base in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (base / PASTA_SAIDA / "manifest.csv").is_file():
            return base
    sys.exit(f"nao achei {PASTA_SAIDA}/manifest.csv — rode o PASSO 3 do testar.py antes")


def carregar(raiz: Path, row: dict):
    with np.load(raiz / PASTA_SAIDA / row["npz_path"]) as z:
        return z["screen"].astype(np.float32), z["detected"].astype(bool)


def desenhar_mao(ax, pts, cor="#2563eb", lw=1.6, ms=9, alpha=1.0):
    """desenha o esqueleto 2D da mão. o y é invertido porque na imagem ele cresce pra baixo."""
    for a, b in P.HAND_BONES:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]],
                color=cor, lw=lw, alpha=alpha, solid_capstyle="round", zorder=2)
    ax.scatter(pts[:, 0], pts[:, 1], s=ms, color=cor, alpha=alpha, zorder=3)
    ax.scatter([pts[P.WRIST, 0]], [pts[P.WRIST, 1]], s=ms * 3.5,
               facecolor="white", edgecolor=cor, lw=1.4, zorder=4)


def ajustar(ax, titulo=None, lim=None, origem=False):
    ax.set_aspect("equal")
    ax.invert_yaxis()
    if lim:
        ax.set_xlim(lim[0]); ax.set_ylim(lim[3], lim[2])
    if origem:
        ax.axhline(0, color="#9ca3af", lw=0.7, ls="--", zorder=1)
        ax.axvline(0, color="#9ca3af", lw=0.7, ls="--", zorder=1)
    if titulo:
        ax.set_title(titulo, fontsize=9)
    ax.tick_params(labelsize=7)


def estagios(raw, det, cfg):
    """devolve o clipe em cada etapa do pipeline, todos (T, 21, 3)."""
    s = {}
    s["1. bruto (tela)"] = raw.copy()
    cheio, _, _ = P.interpolate_gaps(raw, det, max_gap=cfg.max_gap)
    s["2. gaps interpolados"] = cheio
    cortado, det_c = P.trim_to_active_segment(cheio, det, pad=cfg.trim_pad)
    s["3. tempo morto cortado"] = cortado
    s["4. normalizado"] = P.normalize_sequence(cortado, cfg.norm)
    s["5. reamostrado (64)"] = P.temporal_resample(s["4. normalizado"], cfg.target_frames)
    s["6. com augmentation"] = P.augment(
        s["4. normalizado"], np.random.default_rng(7), cfg.aug, cfg.target_frames)
    return s


# ---------------------------------------------------------------- FIGURA 1
def figura1(raiz, rows, cfg):
    row = next((r for r in rows if r["clip_id"] == CLIPE), rows[0]) if CLIPE else rows[0]
    raw, det = carregar(raiz, row)
    s = estagios(raw, det, cfg)

    # a linha 1 usa a etapa 3 (já cortada) e não o bruto, pras três linhas terem o mesmo
    # tamanho e o mesmo frame em cada coluna. no bruto as pontas são NaN e as colunas não batem.
    linhas = ["3. tempo morto cortado", "4. normalizado", "6. com augmentation"]
    ncol = 6
    fig, axes = plt.subplots(3, ncol, figsize=(2.05 * ncol, 6.6))
    for i, nome in enumerate(linhas):
        dados = s[nome]
        idx = np.linspace(0, len(dados) - 1, ncol).round().astype(int)
        # mesma escala na linha toda, pra dar pra comparar os frames
        pts = dados[idx]
        mx, Mx = np.nanmin(pts[..., 0]), np.nanmax(pts[..., 0])
        my, My = np.nanmin(pts[..., 1]), np.nanmax(pts[..., 1])
        pad = 0.12 * max(Mx - mx, My - my, 1e-3)
        lim = ((mx - pad, Mx + pad), None, my - pad, My + pad)
        for j, k in enumerate(idx):
            ax = axes[i, j]
            desenhar_mao(ax, dados[k], cor=["#2563eb", "#059669", "#d97706"][i])
            ajustar(ax, f"frame {k}" if i == 0 else None, lim=lim, origem=(i > 0))
            if j == 0:
                ax.set_ylabel(nome, fontsize=9, fontweight="bold")
    fig.suptitle(
        f"{row['clip_id']}  —  palavra {row['label']}, {row['signer']}\n"
        "linha 1 (tela): a mao PASSEIA pelo quadro e muda de tamanho  |  "
        "linha 2: ancorada na origem, so a FORMA muda  |  linha 3: perturbada",
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = raiz / "comparacao_1_pipeline.png"
    fig.savefig(out, dpi=135); plt.close(fig)
    return out


# ---------------------------------------------------------------- FIGURA 2
def figura2(raiz, rows, cfg):
    porlabel = {}
    for r in rows:
        porlabel.setdefault(r["label"], {}).setdefault(r["signer"], r)
    alvo = PALAVRA_FIG2
    if alvo is None:
        alvo = next((l for l, d in sorted(porlabel.items()) if len(d) >= 2), None)
    if alvo is None or len(porlabel.get(alvo, {})) < 2:
        sys.exit("preciso de 2 sinalizadores diferentes na mesma palavra "
                 "(rode o PASSO 3 com a amostragem espalhada, ou o PASSO 4)")
    sigs = sorted(porlabel[alvo])[:2]
    cores = ["#2563eb", "#dc2626"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    resumo = []
    for col, (titulo, normalizar) in enumerate(
            [("ANTES: coordenadas de tela", False), ("DEPOIS: normalizado", True)]):
        for si, sg in enumerate(sigs):
            raw, det = carregar(raiz, porlabel[alvo][sg])
            cheio, _, _ = P.interpolate_gaps(raw, det, max_gap=cfg.max_gap)
            cortado, _ = P.trim_to_active_segment(cheio, det, pad=cfg.trim_pad)
            dados = P.normalize_sequence(cortado, cfg.norm) if normalizar else cortado
            dados = P.temporal_resample(dados, cfg.target_frames)
            for k in np.linspace(0, len(dados) - 1, 10).round().astype(int):
                desenhar_mao(axes[col], dados[k], cor=cores[si], lw=0.9, ms=3, alpha=0.5)
            if normalizar:
                c = dados.reshape(len(dados), -1, 3).mean(axis=1)
                resumo.append((sg, c.mean(0), np.linalg.norm(
                    dados[:, P.SCALE_BONE[0]] - dados[:, P.SCALE_BONE[1]], axis=-1).mean()))
        ajustar(axes[col], titulo, origem=normalizar)
    import matplotlib.lines as ml
    fig.legend(handles=[ml.Line2D([], [], color=cores[i], lw=2, label=s)
                        for i, s in enumerate(sigs)],
               loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Mesma palavra ({alvo}), dois sinalizadores — 10 frames sobrepostos\n"
                 "esquerda: nuvens separadas (posicao e tamanho diferentes)  |  "
                 "direita: sobrepostas (so a forma distingue)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    out = raiz / "comparacao_2_dois_sinalizadores.png"
    fig.savefig(out, dpi=135); plt.close(fig)
    return out, alvo, sigs


# ---------------------------------------------------------------- FIGURA 3
def figura3(raiz, rows, cfg):
    row = next((r for r in rows if r["clip_id"] == CLIPE), rows[0]) if CLIPE else rows[0]
    raw, det = carregar(raiz, row)
    cheio, _, _ = P.interpolate_gaps(raw, det, max_gap=cfg.max_gap)
    cortado, _ = P.trim_to_active_segment(cheio, det, pad=cfg.trim_pad)
    normal = P.normalize_sequence(cortado, cfg.norm)

    def palma(d):
        # mesma medida da normalização: perímetro/3 do triângulo pulso-indicador-mínimo
        return P.palm_triangle(d)[0]

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    t = np.arange(len(cortado))
    for col, (d, nome) in enumerate([(cortado, "ANTES"), (normal, "DEPOIS")]):
        axes[0, col].plot(t, d[:, P.WRIST, 0], label="pulso x", lw=1.4)
        axes[0, col].plot(t, d[:, P.WRIST, 1], label="pulso y", lw=1.4)
        axes[0, col].set_title(f"{nome} — posicao do pulso", fontsize=9)
        axes[0, col].legend(fontsize=8); axes[0, col].grid(alpha=.3)
        axes[1, col].plot(t, palma(d), color="#059669", lw=1.4)
        axes[1, col].set_title(f"{nome} — escala da palma (triangulo, escala aparente)", fontsize=9)
        axes[1, col].set_xlabel("frame"); axes[1, col].grid(alpha=.3)
    fig.suptitle(f"{row['clip_id']} — o que a normalizacao remove\n"
                 "em cima: o pulso deixa de passear e fica preso em 0  |  "
                 "embaixo: a escala aparente vira ~1", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = raiz / "comparacao_3_invariancia.png"
    fig.savefig(out, dpi=135); plt.close(fig)

    print("\nNUMEROS DA INVARIANCIA (o que deve mudar e o que nao deve):")
    print(f"{'':28} {'ANTES':>12} {'DEPOIS':>12}")
    for nome, f in [("pulso x: desvio-padrao", lambda d: d[:, P.WRIST, 0].std()),
                    ("pulso y: desvio-padrao", lambda d: d[:, P.WRIST, 1].std()),
                    ("largura palma: media", lambda d: palma(d).mean()),
                    ("largura palma: desv-pad", lambda d: palma(d).std()),
                    ("dist. polegar-indicador", lambda d: np.linalg.norm(
                        d[:, 4] - d[:, 8], axis=-1).std())]:
        print(f"{nome:28} {f(cortado):12.4f} {f(normal):12.4f}")
    print("\n  pulso -> 0.0000: translacao eliminada")
    print("  palma mediana nos quadros de frente -> 1.0: escala eliminada")
    print("  (a MEDIA pode ficar um pouco abaixo de 1: quadros de palma de lado")
    print("   encolhem e ficam de fora da mediana de proposito — correcao C4)")
    print("  dist. polegar-indicador CONTINUA variando: a FORMA foi preservada")
    print("  (se essa ultima virasse 0, a normalizacao teria apagado o sinal)")
    print("\n  OBS sobre o grafico de baixo a direita: a largura da palma ainda")
    print("  OSCILA depois de normalizar, e isso esta CERTO. A escala usada e um")
    print("  unico escalar por clipe (a mediana), nao um por frame. Ela tira a")
    print("  distancia da camera — a curva inteira desce para girar em torno de 1 —")
    print("  mas preserva a mao se aproximando/afastando DURANTE o gesto, que e")
    print("  movimento real. Dividir frame a frame achataria essa curva em 1.0")
    print("  constante e injetaria o ruido do estimador na trajetoria.")
    return out


def main():
    raiz = achar_raiz()
    rows = P.read_manifest(raiz / PASTA_SAIDA / "manifest.csv")
    cfg = P.PipelineConfig(target_frames=64)
    print(f"projeto: {raiz}\nclipes no manifest: {len(rows)}\nFIGURA = {FIGURA}\n")

    if FIGURA == 1:
        out = figura1(raiz, rows, cfg)
        print(f">>> ABRA: {out}")
        print("    Linha 1 (azul): a mao se move pelo quadro e muda de tamanho.")
        print("    Linha 2 (verde): pulso cravado na origem, tamanho constante —")
        print("                     o que sobra variando e SO a configuracao dos dedos.")
        print("    Linha 3 (laranja): a mesma forma, perturbada pela augmentation.")
    elif FIGURA == 2:
        out, alvo, sigs = figura2(raiz, rows, cfg)
        print(f">>> ABRA: {out}   (palavra {alvo}, {sigs[0]} vs {sigs[1]})")
        print("    Esquerda: duas nuvens separadas — a rede teria que aprender que")
        print("              'canto superior pequeno' e 'centro grande' sao a mesma letra.")
        print("    Direita:  sobrepostas — o que sobra diferente e so estilo pessoal.")
    elif FIGURA == 3:
        out = figura3(raiz, rows, cfg)
        print(f"\n>>> ABRA: {out}")
    else:
        sys.exit("FIGURA deve ser 1, 2 ou 3")


if __name__ == "__main__":
    main()