"""treina 1 dobra (teste = pessoa1, validação = pessoa2) e guarda a saída bruta do
transformer (logits por quadro, antes de decodificar) em algumas épocas.

uso:    python run_dirty.py [épocas=150]      -> runs/saida_suja/
depois: python plot_evolution.py WILLIAM
        python inspect_raw_output.py --model runs/saida_suja/model_pessoa1.pt --word YURI
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch

import labels as L
import preprocessing as P
import train as T

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
SNAP_EPOCHS = {0, 5, 10, 15, 20, 25, 30, 40, 60, 90, 120, EPOCHS - 1}
OUT = Path("runs/saida_suja"); OUT.mkdir(parents=True, exist_ok=True)

# troco o predict do train.py por um que guarda a saída de validação nas épocas de SNAP_EPOCHS
snaps, calls = {}, {"n": 0}
_orig_predict = T.predict


def predict_spy(model, loader, device):
    out = _orig_predict(model, loader, device)
    ep = calls["n"]; calls["n"] += 1
    if ep in SNAP_EPOCHS and ep < EPOCHS:
        fl, lens, refs = out
        snaps[ep] = dict(logits=fl.numpy().astype(np.float16), lens=lens.numpy(), refs=refs)
    return out


T.predict = predict_spy

# 1ª dobra do LOSO (teste = pessoa1); a pessoa2 sai do treino e vira validação
rows = P.read_manifest(T.MANIFEST)
_, tr_idx, te_idx = next(iter(P.loso_folds(rows)))
tr = [i for i in tr_idx if rows[i]["signer"] != "pessoa2"]
va = [i for i in tr_idx if rows[i]["signer"] == "pessoa2"]
pcfg = P.PipelineConfig(t_max=160)
tcfg = T.TrainConfig(epochs=EPOCHS, min_epochs=EPOCHS, device="cpu")

t0 = time.time()
model, metrics, hist = T.train_fold(tr, va, te_idx, pcfg, tcfg, T.MANIFEST,
                                    log=lambda s: print(s, flush=True))
print(f"tempo total {time.time() - t0:.0f}s", flush=True)

# saída do teste (pessoa1) com o melhor checkpoint
fl_te, len_te, ref_te = _orig_predict(model, T.make_loader(
    P.CTCFingerspellingDataset(T.MANIFEST, pcfg, indices=te_idx, train=False), False, tcfg)[0], "cpu")
torch.save(model.state_dict(), OUT / "model_pessoa1.pt")
with open(OUT / "dirty.pkl", "wb") as fh:
    pickle.dump(dict(val_snaps=snaps,
                     test=dict(logits=fl_te.numpy().astype(np.float16), lens=len_te.numpy(), refs=ref_te),
                     history=hist), fh)
m = {k: v for k, v in metrics.items() if k != "examples"}
json.dump(m, open(OUT / "metrics.json", "w"), indent=2, ensure_ascii=False, default=str)
print(json.dumps(m, indent=1, ensure_ascii=False, default=str))
