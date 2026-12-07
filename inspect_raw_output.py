"""mostra a saída bruta do transformer, antes da decodificação da CTC.

pra cada quadro de saída (depois da subamostragem ×2) o modelo dá 27 logits: blank + A..Z.
a palavra só aparece quando o decodificador passa por essa matriz:

    logits (T', 27) -> softmax -> probabilidades           <- o que este script mostra
                    -> argmax por quadro -> "--WWW-II-LL-LLL-II-AA-MM---"
                    -> colapso (junta repetidas, tira blank) -> "WILLIAM"

uso
    python inspect_raw_output.py --model runs/etapa1/model_pessoa1.pt --word WILLIAM
    python inspect_raw_output.py --model runs/etapa1/model_pessoa1.pt --clip pessoa1__23__pessoa1video1-23
    python inspect_raw_output.py --model ... --word YURI --signer pessoa1 --csv yuri.csv

sai no console (caminho quadro a quadro + top-3) e num PNG com o mapa de calor.
usar um clipe da pessoa de TESTE do modelo (o model_pessoa1.pt não viu a pessoa1);
clipe de treino só mostra memorização.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import labels as L
import preprocessing as P
from decoding import collapse
from model_ctc import FingerspellingCTC

MANIFEST = "data/vidios_surdos_palavras_processed/manifest.csv"
SYMBOLS = "-" + L.ALPHABET  # índice 0 = blank, aparece como '-'


def load_model(path: str, pcfg: P.PipelineConfig, **kw) -> FingerspellingCTC:
    model = FingerspellingCTC(input_dim=pcfg.feature_dim, n_words=len(L.LEXICON),
                              max_len=pcfg.t_max, **kw)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def raw_output(model, ds, i: int):
    """devolve (probabilidades (T', 27), palavra certa, T de entrada, probabilidades de palavra)."""
    x, _, _, word = ds[i]
    logits, word_logits = model(x[None])  # (1, T', 27) e (1, 26)
    probs = torch.softmax(logits[0].float(), -1).numpy()
    return probs, word, x.shape[0], torch.softmax(word_logits[0], -1).numpy()


def path_string(probs: np.ndarray) -> str:
    return "".join(SYMBOLS[k] for k in probs.argmax(-1))


def print_report(probs, word, T_in, word_probs, clip_id, top=3):
    path = path_string(probs)
    print(f"\n{clip_id}  ·  referência = {word}  ·  T entrada = {T_in}  ->  T' saída = {len(probs)}")
    print(f"caminho argmax (1 símbolo por quadro de saída, '-' = blank):\n  {path}")
    print(f"colapso B  ->  {collapse(probs.argmax(-1))}")
    print(f"fração de blank: {np.mean(probs.argmax(-1) == L.BLANK):.2f}  ·  "
          f"cabeça auxiliar de palavra: {L.LEXICON[int(word_probs.argmax())]} "
          f"({word_probs.max():.2f})")
    print(f"\n  t   argmax  top-{top} (símbolo:prob)")
    for t, p in enumerate(probs):
        order = np.argsort(-p)[:top]
        cells = "  ".join(f"{SYMBOLS[k]}:{p[k]:.2f}" for k in order)
        mark = "" if order[0] == L.BLANK else "   <-"
        print(f"  {t:3d}  {SYMBOLS[order[0]]:^6}  {cells}{mark}")


def plot_heatmap(probs, word, clip_id, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(max(8, len(probs) * 0.16), 7.5),
                                   gridspec_kw=dict(height_ratios=[1, 4]), sharex=True)
    t = np.arange(len(probs))
    ax0.plot(t, probs[:, L.BLANK], color="0.4", lw=1.4, label="p(blank)")
    ax0.plot(t, 1 - probs[:, L.BLANK], color="#c2410c", lw=1.4, label="p(alguma letra)")
    ax0.set_ylim(0, 1.02); ax0.legend(loc="upper right", fontsize=8, frameon=False)
    ax0.set_title(f"{clip_id} — referência {word} — caminho: {path_string(probs)}", fontsize=9)
    ax1.imshow(probs[:, 1:].T, aspect="auto", cmap="Blues", vmin=0, vmax=1,
               interpolation="nearest", origin="upper")
    ax1.set_yticks(range(26)); ax1.set_yticklabels(list(L.ALPHABET), fontsize=7)
    for c in set(word):  # pinta as letras da palavra
        ax1.get_yticklabels()[L.CHAR2ID[c] - 1].set_color("#c2410c")
        ax1.get_yticklabels()[L.CHAR2ID[c] - 1].set_fontweight("bold")
    ax1.set_xlabel("quadro de saída (30 fps ÷ 2 = 15 por segundo)")
    ax1.set_ylabel("p(letra | x, t)")
    fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)
    print(f"\nfigura: {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", default=MANIFEST)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--clip", help="clip_id exato do manifest")
    g.add_argument("--word", help="palavra (pega o 1º clipe dela do --signer)")
    ap.add_argument("--signer", default="pessoa1", help="sinalizante de TESTE da dobra")
    ap.add_argument("--t-max", type=int, default=160)
    ap.add_argument("--subsample", type=int, default=2)
    ap.add_argument("--csv", help="salva as 27 posteriores por quadro em CSV")
    ap.add_argument("--png", help="nome da figura (padrão: raw_<clip>.png)")
    a = ap.parse_args()

    pcfg = P.PipelineConfig(t_max=a.t_max)
    rows = P.read_manifest(a.manifest)
    if a.clip:
        idx = [i for i, r in enumerate(rows) if r["clip_id"] == a.clip]
    else:
        idx = [i for i, r in enumerate(rows)
               if L.word_for(r["label"]) == L.normalize_word(a.word) and r["signer"] == a.signer]
    if not idx:
        raise SystemExit("nenhum clipe encontrado")
    ds = P.CTCFingerspellingDataset(a.manifest, pcfg, indices=idx[:1], train=False)
    model = load_model(a.model, pcfg, subsample=a.subsample)
    probs, word, T_in, wp = raw_output(model, ds, 0)
    clip_id = ds.rows[0]["clip_id"]
    print_report(probs, word, T_in, wp, clip_id)
    plot_heatmap(probs, word, clip_id, a.png or f"raw_{clip_id}.png")
    if a.csv:
        header = "t," + ",".join(["blank"] + list(L.ALPHABET))
        np.savetxt(a.csv, np.column_stack([np.arange(len(probs)), probs]), delimiter=",",
                   header=header, comments="", fmt=["%d"] + ["%.4f"] * 27)
        print(f"posteriores: {a.csv}")


if __name__ == "__main__":
    main()
