"""treino LOSO: encoder transformer + CTC letra a letra.

- cada dobra deixa uma pessoa de fora pro teste, usado uma vez só, no final.
- parada antecipada e melhor checkpoint saem de uma pessoa de validação tirada das
  3 de treino (muda a cada dobra), nunca da de teste.
- o checkpoint é escolhido pelo CER guloso. a acurácia no léxico de 26 também sai,
  mas é inflada porque as 26 iniciais são todas diferentes.
- a paciência só começa a contar depois de min_epochs: o CER de validação fica em
  1,0 por várias épocas (fase "só blank" da CTC) antes de cair.

uso
    python train.py                       # 4 dobras
    python train.py --epochs 3 --folds 1  # só pra ver se roda
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

import labels as L
import preprocessing as P
from decoding import cer, evaluate, greedy_decode
from model_ctc import FingerspellingCTC, count_params

MANIFEST = "data/vidios_surdos_palavras_processed/manifest.csv"


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    lam_start: float = 1.0  # peso da perda de palavra no começo...
    lam_end: float = 0.3  # ...caindo até aqui no fim do aquecimento
    patience: int = 40
    min_epochs: int = 100  # a paciência só conta depois disso
    grad_clip: float = 1.0
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.2
    pos_encoding: str = "learned"  # "rope" pro tempo real (precisa retreinar)
    conv_kernel: int = 0
    subsample: int = 2  # testar 1, 2 e 3
    num_workers: int = 0
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")


class BucketBatchSampler(Sampler):
    """junta clipes de tamanho parecido no mesmo batch, pra ter menos padding."""

    def __init__(self, lengths, batch_size: int, shuffle: bool, seed: int = 0):
        self.lengths, self.bs, self.shuffle, self.seed, self.epoch = list(lengths), batch_size, shuffle, seed, 0

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        jitter = rng.random(len(self.lengths)) * 8 if self.shuffle else 0
        order = np.argsort(np.asarray(self.lengths) + jitter)
        batches = [order[i:i + self.bs].tolist() for i in range(0, len(order), self.bs)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.bs - 1) // self.bs


def make_loader(ds, train: bool, tcfg: TrainConfig):
    lengths = [P._active_len(r, ds.cfg) for r in ds.rows]
    sampler = BucketBatchSampler(lengths, tcfg.batch_size, shuffle=train, seed=tcfg.seed)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=P.ctc_collate,
                        num_workers=tcfg.num_workers)
    return loader, sampler


def check_ctc_feasible(model: FingerspellingCTC, ds) -> None:
    """confere se todo clipe tem quadros suficientes pra CTC: ceil(T/subsample) >= letras + repetidas.
    se não tiver, a perda vira infinito e o zero_infinity=True esconderia isso como gradiente zero.
    """
    bad = []
    for r, w in zip(ds.rows, ds.words):
        T = min(P._active_len(r, ds.cfg), ds.cfg.t_max)
        if int(model.out_lengths(torch.tensor(T))) < L.ctc_min_frames(w):
            bad.append((r["clip_id"], T, w))
    if bad:
        raise ValueError(f"{len(bad)} clipes inviáveis para a CTC com subsample="
                         f"{model.subsample}: {bad[:5]}")


@torch.no_grad()
def predict(model, loader, device):
    """logits por quadro de saída, tamanhos de saída e palavras de referência."""
    model.eval()
    logits, lens, refs = [], [], []
    for b in loader:
        fl, _ = model(b["x"].to(device), b["mask"].to(device))
        for i, n in enumerate(model.out_lengths(b["input_lengths"]).tolist()):
            logits.append(fl[i, :n].float().cpu()); lens.append(n)
        refs += b["words"]
    T = max(lens)
    pad = torch.full((len(logits), T, logits[0].size(-1)), -1e4)
    pad[..., L.BLANK] = 0.0  # padding conta como blank certo
    for i, lg in enumerate(logits):
        pad[i, :len(lg)] = lg
    return pad, torch.tensor(lens), refs


def train_fold(train_idx, val_idx, test_idx, pcfg: P.PipelineConfig, tcfg: TrainConfig,
               manifest: str = MANIFEST, log=print):
    torch.manual_seed(tcfg.seed); np.random.seed(tcfg.seed)
    dev = tcfg.device
    ds_tr = P.CTCFingerspellingDataset(manifest, pcfg, indices=train_idx, train=True)
    ds_va = P.CTCFingerspellingDataset(manifest, pcfg, indices=val_idx, train=False)
    ds_te = P.CTCFingerspellingDataset(manifest, pcfg, indices=test_idx, train=False)
    dl_tr, samp = make_loader(ds_tr, True, tcfg)
    dl_va, _ = make_loader(ds_va, False, tcfg)
    dl_te, _ = make_loader(ds_te, False, tcfg)

    model = FingerspellingCTC(input_dim=pcfg.feature_dim, d_model=tcfg.d_model,
                              n_heads=tcfg.n_heads, n_layers=tcfg.n_layers, d_ff=tcfg.d_ff,
                              n_words=len(L.LEXICON), max_len=pcfg.t_max, dropout=tcfg.dropout,
                              pos_encoding=tcfg.pos_encoding, conv_kernel=tcfg.conv_kernel,
                              subsample=tcfg.subsample).to(dev)
    for ds in (ds_tr, ds_va, ds_te):
        check_ctc_feasible(model, ds)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    steps = len(dl_tr)
    total, warm = tcfg.epochs * steps, max(1, tcfg.warmup_epochs * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    log(f"  parâmetros: {count_params(model):,} | treino {len(ds_tr)} val {len(ds_va)} "
        f"teste {len(ds_te)} | device {dev}")

    best, best_state, bad, history = float("inf"), None, 0, []
    for ep in range(tcfg.epochs):
        t0 = time.time()
        model.train(); ds_tr.set_epoch(ep); samp.set_epoch(ep)
        lam = tcfg.lam_end + (tcfg.lam_start - tcfg.lam_end) * max(0.0, 1 - ep / max(1, tcfg.warmup_epochs))
        tot = 0.0
        for b in dl_tr:
            fl, wl = model(b["x"].to(dev), b["mask"].to(dev))
            log_probs = F.log_softmax(fl.float(), -1).transpose(0, 1)  # (T, B, C)
            out_len = model.out_lengths(b["input_lengths"])  # tamanho depois da subamostragem
            loss_ctc = F.ctc_loss(log_probs.cpu() if dev == "mps" else log_probs,
                                  b["targets"], out_len, b["target_lengths"],
                                  blank=L.BLANK, zero_infinity=True)
            wid = b["word_idx"].to(dev)
            loss_w = (F.cross_entropy(wl, wid, ignore_index=-100, label_smoothing=0.1)
                      if (wid != -100).any() else wl.sum() * 0.0)
            loss = loss_ctc.to(dev) + lam * loss_w
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step(); sched.step()
            tot += loss.item()
        fl_va, len_va, ref_va = predict(model, dl_va, dev)
        cer_va = cer(greedy_decode(fl_va, len_va), ref_va)
        blank_va = float((fl_va.argmax(-1) == L.BLANK).float().mean())
        history.append(dict(epoch=ep, loss=tot / steps, cer_val=cer_va, blank_val=blank_va))
        if ep % 10 == 0 or ep == tcfg.epochs - 1:
            log(f"  ép {ep:3d}  perda {tot / steps:.3f}  CER val {cer_va:.3f}  "
                f"blank {blank_va:.2f}  λ {lam:.2f}  ({time.time() - t0:.1f}s)")
        if cer_va < best:
            best, best_state, bad = cer_va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg.patience and ep >= tcfg.min_epochs:  # só para depois de min_epochs
                log(f"  parada antecipada na época {ep} (melhor CER val {best:.3f})")
                break
    model.load_state_dict(best_state)
    fl_te, len_te, ref_te = predict(model, dl_te, dev)  # teste: roda uma vez só
    metrics = evaluate(fl_te, len_te, ref_te)
    metrics.update(best_val_cer=best, n_resampled_train=ds_tr.n_resampled)
    return model, metrics, history


def run_loso(pcfg: P.PipelineConfig, tcfg: TrainConfig, out: str = "runs/etapa1",
             manifest: str = MANIFEST, folds: int | None = None):
    out_dir = Path(out); out_dir.mkdir(parents=True, exist_ok=True)
    rows = P.read_manifest(manifest)
    results = {}
    for k, (test_signer, tr_idx, te_idx) in enumerate(P.loso_folds(rows)):
        if folds is not None and k >= folds:
            break
        inner = sorted({rows[i]["signer"] for i in tr_idx})
        val_signer = inner[k % len(inner)]  # muda a cada dobra
        tr = [i for i in tr_idx if rows[i]["signer"] != val_signer]
        va = [i for i in tr_idx if rows[i]["signer"] == val_signer]
        print(f"\nDobra {k + 1}: teste={test_signer}  validação={val_signer}")
        model, m, hist = train_fold(tr, va, te_idx, pcfg, tcfg, manifest)
        m["val_signer"] = val_signer
        results[test_signer] = m
        torch.save(model.state_dict(), out_dir / f"model_{test_signer}.pt")
        (out_dir / f"history_{test_signer}.json").write_text(json.dumps(hist))
        print(f"  TESTE {test_signer}: CER {m['cer_greedy']:.3f} | palavra (gulosa) "
              f"{m['word_acc_greedy']:.3f} | léxico 26 {m['word_acc_lex26']:.3f} | "
              f"léxico distrator {m['word_acc_lex_distractor']:.3f}")
    cers = np.array([m["cer_greedy"] for m in results.values()])
    summary = dict(cer_mean=float(cers.mean()),
                   cer_std=float(cers.std(ddof=1)) if len(cers) > 1 else 0.0,
                   folds=results, pipeline=_cfg_dict(pcfg), train=asdict(tcfg))
    (out_dir / "loso_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"\nCER LOSO = {summary['cer_mean']:.3f} ± {summary['cer_std']:.3f}"
          f"   ({out_dir / 'loso_results.json'})")
    return summary


def _cfg_dict(pcfg):
    d = asdict(pcfg)
    return json.loads(json.dumps(d, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default="runs/etapa1")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--folds", type=int, default=None, help="rodar só as N primeiras dobras")
    ap.add_argument("--t-max", type=int, default=160, help="p95 do `report-ctc` (151) + folga")
    ap.add_argument("--subsample", type=int, default=2)
    ap.add_argument("--pos-encoding", choices=["learned", "rope"], default="learned")
    ap.add_argument("--conv-kernel", type=int, default=0)
    ap.add_argument("--causal-scale", type=int, default=0, help="N > 0: escala causal [C5]")
    a = ap.parse_args()
    pcfg = P.PipelineConfig(t_max=a.t_max, norm=P.NormConfig(causal_window=a.causal_scale))
    tcfg = TrainConfig(epochs=a.epochs, subsample=a.subsample, pos_encoding=a.pos_encoding,
                       conv_kernel=a.conv_kernel)
    run_loso(pcfg, tcfg, a.out, a.manifest, a.folds)


if __name__ == "__main__":
    main()
