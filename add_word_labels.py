"""acrescenta no manifest.csv colunas com a palavra de cada clipe.

não mexe em label (nº da pasta) nem em label_idx (0..25), que o resto do código usa.
colunas novas:

  word_raw        grafia original        ITÁLIA
  word            sem acento             ITALIA  (o que a CTC vê)
  target          ids da CTC             9 20 1 12 9 1
  n_letters       nº de letras           6
  ctc_min_frames  letras + repetidas     6 (WILLIAM = 8)

pode rodar de novo, ele recalcula tudo. rodar depois de cada reextração.
uso: python add_word_labels.py [caminho/do/manifest.csv]
"""
from __future__ import annotations

import csv
import shutil
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import labels as L

DEFAULT = "data/vidios_surdos_palavras_processed/manifest.csv"
NEW_COLS = ("word_raw", "word", "target", "n_letters", "ctc_min_frames")


def main(path: str = DEFAULT) -> None:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        base_cols = [c for c in reader.fieldnames if c not in NEW_COLS]

    # confere tudo antes de escrever
    errors = []
    for r in rows:
        lab = r["label"].strip()
        if lab not in L.FOLDER_TO_WORD:
            errors.append(f"{r['clip_id']}: pasta {lab!r} fora do mapeamento")
            continue
        n = int(lab)
        word = L.word_for(lab)
        if int(r["label_idx"]) != n - 1:  # label_idx tem que ser pasta - 1
            errors.append(f"{r['clip_id']}: label_idx={r['label_idx']} != {n - 1}")
        if word[0] != L.ALPHABET[n - 1]:  # a palavra tem que começar com a letra da pasta
            errors.append(f"{r['clip_id']}: {word} não começa com {L.ALPHABET[n - 1]}")
        if f"__{lab}__" not in r["clip_id"] or f"/{lab}/" not in r["video_path"]:
            errors.append(f"{r['clip_id']}: pasta do vídeo não confere com label")
    if errors:
        sys.exit("Manifest inconsistente, nada foi escrito:\n  " + "\n  ".join(errors[:20]))

    # backup e escrita
    bak = path.with_name(f"{path.stem}.antes_word_{date.today():%Y-%m-%d}{path.suffix}")
    if not bak.exists():
        shutil.copy2(path, bak)

    for r in rows:
        w = L.word_for(r["label"])
        r["word_raw"] = L.FOLDER_TO_WORD[r["label"].strip()]
        r["word"] = w
        r["target"] = " ".join(map(str, L.encode(w)))
        r["n_letters"] = len(w)
        r["ctc_min_frames"] = L.ctc_min_frames(w)

    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=base_cols + list(NEW_COLS))
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)

    # resumo
    per_word = Counter(r["word"] for r in rows)
    per_cell = Counter((r["word"], r["signer"]) for r in rows)
    signers = sorted({r["signer"] for r in rows})
    print(f"{len(rows)} clipes · {len(per_word)} palavras · backup: {bak.name}")
    print(f"{'pasta':>5}  {'palavra':<11}" + "".join(f"{s:>9}" for s in signers) + "  total")
    for k in sorted(L.FOLDER_TO_WORD, key=int):
        w = L.word_for(k)
        cells = [per_cell[(w, s)] for s in signers]
        flag = "" if all(c == 10 for c in cells) else "  <- incompleto"
        print(f"{k:>5}  {w:<11}" + "".join(f"{c:>9}" for c in cells) + f"  {per_word[w]:>5}{flag}")


if __name__ == "__main__":
    main(*sys.argv[1:])
