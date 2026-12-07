"""rótulos: pasta do vídeo -> palavra -> letras pra CTC.

pasta N = palavra que começa com a N-ésima letra (1 = AMANDA, ..., 26 = ZIMBABWE).
"""
from __future__ import annotations

import unicodedata

FOLDER_TO_WORD: dict[str, str] = {
    "1": "AMANDA",      "2": "BEATRIZ",    "3": "CAMILA",     "4": "DUBLIN",
    "5": "EDUARDO",     "6": "FERNANDO",   "7": "GABRIELA",   "8": "HELSINQUE",
    "9": "ITÁLIA",      "10": "JACARTA",   "11": "KYOTO",     "12": "LUXEMBURGO",
    "13": "MARIANA",    "14": "NAIROBI",   "15": "OSLO",      "16": "PORTUGAL",
    "17": "QATAR",      "18": "RAPHAEL",   "19": "SAMUEL",    "20": "TOKYO",
    "21": "URUGUAI",    "22": "VANCOUVER", "23": "WILLIAM",   "24": "XANGAI",
    "25": "YURI",       "26": "ZIMBABWE",
}

# 26 letras A-Z. na CTC o blank é 0 e as letras vão de 1 a 26
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0
N_CLASSES = len(ALPHABET) + 1            # 27
CHAR2ID = {c: i + 1 for i, c in enumerate(ALPHABET)}  # letra -> id
ID2CHAR = {i + 1: c for i, c in enumerate(ALPHABET)}  # id -> letra


def normalize_word(word: str) -> str:
    """tira acento e põe em maiúscula: ITÁLIA -> ITALIA.
    o alfabeto manual não tem letra acentuada.
    """
    s = unicodedata.normalize("NFD", word.strip().upper())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")  # fica a letra, sai o acento
    bad = sorted({ch for ch in s if ch not in CHAR2ID})
    if bad:
        raise ValueError(f"{word!r}: caracteres fora do alfabeto manual: {bad}")
    return s


def word_for(label: str) -> str:
    """rótulo ('1'..'26' ou a própria palavra) -> palavra normalizada"""
    label = str(label).strip()
    return normalize_word(FOLDER_TO_WORD.get(label, label))


def encode(word: str) -> list[int]:
    return [CHAR2ID[c] for c in normalize_word(word)]


def ctc_min_frames(word: str) -> int:
    """menor nº de quadros de saída que a CTC aceita: nº de letras + nº de letras
    repetidas seguidas (o LL de WILLIAM precisa de um blank entre os dois L).
    """
    w = normalize_word(word)
    return len(w) + sum(a == b for a, b in zip(w, w[1:]))


LEXICON = [word_for(k) for k in sorted(FOLDER_TO_WORD, key=int)]
