"""decodificação da CTC e métricas.

os mesmos logits são lidos de 3 jeitos:
  greedy_decode         letra a letra, sem vocabulário fixo. é a métrica principal (CER)
                        e é o que roda em tempo real (StreamingCTCDecoder)
  lexicon_decode(26)    escolhe entre as 26 palavras. fica inflado porque basta acertar a inicial
  lexicon_decode(~130)  léxico com palavras de mesma inicial: mostra se o modelo lê além da 1ª letra
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from labels import ALPHABET, BLANK, CHAR2ID, ID2CHAR, LEXICON, normalize_word as normalize_label

# --- léxicos ---
TARGET_LEXICON = list(LEXICON)  # as 26 palavras do labels.py

# 4 distratores por inicial. vários são quase iguais às palavras certas (MARINA, CAMILO,
# EDUARDA...), então só dá pra separar lendo as letras do meio.
DISTRACTORS = """
ALINE ANDRE ANGOLA AMELIA  BEATRICE BRUNO BERLIM BOLIVIA  CAMILO CAROLINA CAIRO CANADA
DUBAI DANIEL DIEGO DENISE  EDUARDA ELIANA EQUADOR EGITO  FERNANDA FELIPE FRANCA FLORIDA
GABRIEL GUSTAVO GRECIA GOIANIA  HELENA HUGO HAVANA HAITI  ISABELA IGOR IRLANDA ISRAEL
JOANA JULIA JAPAO JAMAICA  KATIA KEVIN KARINA KIEV  LUCAS LONDRES LUANDA LISBOA
MARINA MARIA MADRID MOSCOU  NATALIA NAPOLES NICOLAS NEPAL  OSCAR OLGA OTAVIO OMAN
PAULO PARIS PEDRO PERU  QUENIA QUITO QUEILA QUIRINO  RAFAEL ROMA RICARDO RUSSIA
SAMARA SAMANTA SANTIAGO SUECIA  TOLEDO TIAGO TUNISIA TEREZA  UBERABA URSULA UCRANIA UGANDA
VALENCIA VITORIA VENEZA VALTER  WAGNER WESLEY WALTER WANDA  XAVIER XINGU XERXES XAPURI
YARA YASMIN YOLANDA YAGO  ZURIQUE ZILDA ZACARIAS ZAMBIA
""".split()
DISTRACTOR_LEXICON = TARGET_LEXICON + [w for w in map(normalize_label, DISTRACTORS)
                                       if w not in TARGET_LEXICON]


# --- decodificação ---
def collapse(path) -> str:
    """colapso da CTC: junta as repetições seguidas e depois tira os blanks."""
    out, prev = [], None
    for k in path:
        k = int(k)
        if k != prev and k != BLANK:
            out.append(ID2CHAR[k])
        prev = k
    return "".join(out)


def greedy_decode(frame_logits: torch.Tensor, input_lengths: torch.Tensor) -> list[str]:
    """pega a letra mais provável de cada quadro e colapsa. O(T)."""
    paths = frame_logits.argmax(-1).cpu()
    return [collapse(p[: int(L)].tolist()) for p, L in zip(paths, input_lengths)]


@torch.no_grad()
def lexicon_scores(frame_logits, input_lengths, lexicon: list[str]) -> torch.Tensor:
    """log p(palavra | x) exato pra cada palavra do léxico, pelo forward da CTC. devolve (B, W)."""
    log_probs = F.log_softmax(frame_logits.float().cpu(), -1).transpose(0, 1)  # (T, B, C)
    input_lengths = input_lengths.cpu()
    B = frame_logits.size(0)
    scores = torch.empty(B, len(lexicon))
    for w, word in enumerate(lexicon):
        tgt = torch.tensor([CHAR2ID[c] for c in word]).unsqueeze(0).expand(B, -1)
        tlen = torch.full((B,), len(word), dtype=torch.long)
        nll = F.ctc_loss(log_probs, tgt, input_lengths, tlen, blank=BLANK,
                         reduction="none", zero_infinity=False)
        scores[:, w] = -nll.cpu()  # inf = palavra impossível pra esse clipe
    return scores


def lexicon_decode(frame_logits, input_lengths, lexicon: list[str]) -> list[str]:
    idx = lexicon_scores(frame_logits, input_lengths, lexicon).argmax(-1)
    return [lexicon[i] for i in idx.tolist()]


class StreamingCTCDecoder:
    """pro tempo real: recebe as probabilidades de 1 quadro de saída por vez e solta a letra no pico.
    `word_gap` blanks seguidos fecham a palavra. como o modelo subamostra, isso conta em quadros
    de saída: 8 ≈ 0,5 s (30 fps, subsample=2).
    """

    def __init__(self, min_prob: float = 0.6, word_gap: int = 8, lexicon: list[str] | None = None):
        self.min_prob, self.word_gap, self.lexicon = min_prob, word_gap, lexicon
        self.reset()

    def reset(self):
        self.prev, self.blank_run, self.letters = BLANK, 0, []

    def step(self, probs) -> tuple[str | None, str | None]:
        """probs: (27,) de um quadro. devolve (letra emitida ou None, palavra fechada ou None)."""
        probs = np.asarray(probs)
        k = int(probs.argmax())
        if probs[k] < self.min_prob:
            k = BLANK  # pouca confiança conta como blank
        letter = None
        if k != BLANK and k != self.prev:  # mesma regra do colapso: LL precisa de blank entre os dois L
            letter = ID2CHAR[k]
            self.letters.append(letter)
        self.blank_run = self.blank_run + 1 if k == BLANK else 0
        self.prev = k
        if self.blank_run == self.word_gap and self.letters:
            word = "".join(self.letters)
            self.letters = []
            return letter, word
        return letter, None

    def suggest(self, word: str) -> str | None:
        """sugere (não troca) a palavra do léxico mais parecida, por distância de edição."""
        if not self.lexicon:
            return None
        return min(self.lexicon, key=lambda w: edit_distance(word, w))


# --- métricas ---
def _ed_table(a: str, b: str) -> np.ndarray:
    D = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    D[:, 0] = np.arange(len(a) + 1); D[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return D


def edit_distance(a: str, b: str) -> int:
    return int(_ed_table(a, b)[-1, -1])


def cer(hyps: list[str], refs: list[str]) -> float:
    """CER = soma das distâncias de edição / soma do tamanho das referências."""
    return sum(edit_distance(h, r) for h, r in zip(hyps, refs)) / max(1, sum(map(len, refs)))


def aligned_correct(ref: str, hyp: str) -> list[bool]:
    """pra cada letra da referência: True se ela foi acertada no melhor alinhamento."""
    D = _ed_table(ref, hyp)
    i, j, ok = len(ref), len(hyp), [False] * len(ref)
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1] and D[i, j] == D[i - 1, j - 1]:
            ok[i - 1] = True; i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j - 1] + 1:
            i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def position_accuracy(hyps, refs) -> dict:
    """acurácia por posição da letra. se a inicial for bem maior que o resto, o modelo tá usando o atalho da inicial."""
    hit, tot = defaultdict(int), defaultdict(int)
    for h, r in zip(hyps, refs):
        for p, ok in enumerate(aligned_correct(r, h)):
            pos = "inicial" if p == 0 else ("final" if p == len(r) - 1 else "medial")
            hit[pos] += ok; tot[pos] += 1
    return {k: hit[k] / tot[k] for k in ("inicial", "medial", "final") if tot[k]}


def letter_confusion(hyps, refs) -> dict:
    """acurácia de cada letra (pela tabela de alinhamento)."""
    hit, tot = defaultdict(int), defaultdict(int)
    for h, r in zip(hyps, refs):
        for c, ok in zip(r, aligned_correct(r, h)):
            hit[c] += ok; tot[c] += 1
    return {c: (hit[c] / tot[c], tot[c]) for c in ALPHABET if tot[c]}


def evaluate(frame_logits, input_lengths, refs: list[str]) -> dict:
    """roda todas as métricas de uma dobra."""
    greedy = greedy_decode(frame_logits, input_lengths)
    lex26 = lexicon_decode(frame_logits, input_lengths, TARGET_LEXICON)
    lexd = lexicon_decode(frame_logits, input_lengths, DISTRACTOR_LEXICON)

    def acc(h, r):
        return float(np.mean([a == b for a, b in zip(h, r)])) if r else float("nan")

    sub = lambda words: [i for i, r in enumerate(refs) if r in words]
    ky = sub({"KYOTO", "TOKYO"}); wl = sub({"WILLIAM"})
    blank_frac = float(np.mean([(frame_logits[b, :L].argmax(-1) == BLANK).float().mean().item()
                                for b, L in enumerate(input_lengths.tolist())]))
    return dict(
        cer_greedy=cer(greedy, refs),  # métrica principal
        word_acc_greedy=acc(greedy, refs),
        word_acc_lex26=acc(lex26, refs),  # inflada pelo atalho da inicial
        word_acc_lex_distractor=acc(lexd, refs),
        position_acc=position_accuracy(greedy, refs),
        kyoto_tokyo_acc=acc([greedy[i] for i in ky], [refs[i] for i in ky]) if ky else None,
        william_cer=cer([greedy[i] for i in wl], [refs[i] for i in wl]) if wl else None,
        blank_fraction=blank_frac,  # perto de 1 = colapsou pra blank
        examples=list(zip(refs[:8], greedy[:8])),
    )
