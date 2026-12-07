"""pré-processamento da datilologia em LIBRAS (uma mão).

os landmarks são extraídos UMA vez e salvos em disco (lento, depende do MediaPipe).
normalização e augmentation rodam no treino (rápido, só NumPy, sorteia de novo a cada época).

    etapa 1  extract_dataset()      vídeo -> landmarks brutos (.npz) + manifest.csv
    etapa 2  normalize_sequence()   brutos -> centrados no pulso e na mesma escala
    etapa 3  augment()              normalizados -> perturbados (só no treino)
    etapa 4  datasets + loso_folds  -> tensores (T, 66) + máscaras

só a etapa 1 precisa de mediapipe/opencv; o resto é NumPy (+ torch nos datasets).
`python preprocessing.py selftest` testa as etapas 2-4 sem precisar de vídeo.
as correções de 2026-11-03 estão explicadas no CORRECOES.md.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

LOG = logging.getLogger("preprocessing")

# 21 pontos da mão do MediaPipe. a ordem é a do modelo, não mexer.
N_LANDMARKS = 21
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4 # polegar
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8 # indicador
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12  # médio
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16 # anelar
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20  # mínimo


HAND_BONES: tuple[tuple[int, int], ...] = (
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP), (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP), (PINKY_DIP, PINKY_TIP),
)

SCALE_BONE = (INDEX_MCP, PINKY_MCP)  # largura da palma (escala antiga, só pra comparar)

SCALE_TRIANGLE = (WRIST, INDEX_MCP, PINKY_MCP)  # triângulo pulso-indicador-mínimo: a régua da escala

# índice do ponto extra com a trajetória do pulso (posição do pulso / escala).
# fica junto dos 21 landmarks pra passar pelas mesmas operações de tempo e rotação.
TRAJ = N_LANDMARKS  # 22º ponto


# ==========================================================================
# etapa 1: extração
# ==========================================================================

@dataclass(frozen=True)
class ExtractConfig:
    """opções do HandLandmarker do MediaPipe."""

    model_path: str = "hand_landmarker.task"
    num_hands: int = 1  # o dataset é de uma mão só
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    # o MediaPipe divide x pela largura e y pela altura do vídeo, então em 16:9 o x fica
    # achatado. multiplicar x (e z, que usa a escala do x) por W/H deixa as distâncias certas.
    correct_aspect_ratio: bool = True
    # também salva os hand_world_landmarks (em metros, origem no pulso), pra comparar.
    store_world_landmarks: bool = True


@dataclass
class ClipRecord:
    """tudo o que a etapa 1 sabe de um clipe."""

    clip_id: str
    video_path: str
    label: str
    signer: str
    screen: np.ndarray  # (T, 21, 3), NaN onde não detectou
    world: np.ndarray | None  # (T, 21, 3) em metros, NaN onde não detectou
    detected: np.ndarray  # (T,)
    handedness: np.ndarray  # (T,) 0 = esquerda, 1 = direita, -1 = sem mão
    scores: np.ndarray  # (T,) confiança da detecção, NaN se não detectou
    fps: float
    width: int
    height: int

    @property
    def valid_ratio(self) -> float:
        return float(self.detected.mean()) if self.detected.size else 0.0

    def majority_hand(self) -> str:
        seen = self.handedness[self.handedness >= 0]
        if seen.size == 0:
            return "none"
        return "Right" if seen.mean() > 0.5 else "Left"


def extract_clip(
    video_path: str | Path,
    landmarker,
    cfg: ExtractConfig,
    *,
    clip_id: str = "",
    label: str = "",
    signer: str = "",
) -> ClipRecord:
    """roda o HandLandmarker em modo VIDEO num clipe.

    - converte BGR -> RGB antes do mp.Image
    - timestamps em ms sempre crescentes (o modo VIDEO recusa fora de ordem, e int(1000/fps)
      acumula erro de arredondamento)
    - frame sem mão vira NaN, nunca 0: zero é um valor válido de landmark e estragaria
      médias e interpolação depois
    - se aparecer uma 2ª mão por engano, fica a de maior confiança
    """
    import cv2  # só a etapa 1 usa
    import mediapipe as mp

    path = str(video_path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0:
        LOG.warning("%s: unusable FPS metadata, assuming 30", path)
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
    aspect = (width / height) if cfg.correct_aspect_ratio else 1.0

    screen_frames: list[np.ndarray] = []
    world_frames: list[np.ndarray] = []
    detected: list[bool] = []
    handed: list[int] = []
    scores: list[float] = []

    nan_hand = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
    frame_idx, last_ts = 0, -1

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int(round(frame_idx * 1000.0 / fps))
        if ts <= last_ts:  # garante que sempre cresce
            ts = last_ts + 1
        last_ts = ts

        result = landmarker.detect_for_video(mp_image, ts)
        best = _select_best_hand(result)

        if best is None:
            screen_frames.append(nan_hand.copy())
            world_frames.append(nan_hand.copy())
            detected.append(False)
            handed.append(-1)
            scores.append(np.nan)
        else:
            i, hand_label, score = best
            pts = np.array(
                [[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[i]],
                dtype=np.float32,
            )
            # o z usa a mesma escala do x, então leva a mesma correção
            pts[:, 0] *= aspect
            pts[:, 2] *= aspect
            screen_frames.append(pts)

            if cfg.store_world_landmarks and result.hand_world_landmarks:
                world_frames.append(
                    np.array(
                        [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[i]],
                        dtype=np.float32,
                    )
                )
            else:
                world_frames.append(nan_hand.copy())

            detected.append(True)
            handed.append(1 if hand_label.lower().startswith("r") else 0)
            scores.append(float(score))

        frame_idx += 1

    cap.release()

    if frame_idx == 0:
        raise IOError(f"video decoded 0 frames: {path}")

    return ClipRecord(
        clip_id=clip_id or Path(path).stem,
        video_path=path,
        label=label,
        signer=signer,
        screen=np.stack(screen_frames),
        world=np.stack(world_frames) if cfg.store_world_landmarks else None,
        detected=np.array(detected, dtype=bool),
        handedness=np.array(handed, dtype=np.int8),
        scores=np.array(scores, dtype=np.float32),
        fps=float(fps),
        width=width,
        height=height,
    )


def _select_best_hand(result) -> tuple[int, str, float] | None:
    """detecção de maior confiança, ou None se o frame não tem mão."""
    if not result.hand_landmarks:
        return None
    best_i, best_score, best_label = 0, -1.0, "Unknown"
    for i, cats in enumerate(result.handedness):
        if not cats:
            continue
        if cats[0].score > best_score:
            best_i, best_score, best_label = i, cats[0].score, cats[0].category_name
    return best_i, best_label, best_score


def build_landmarker(cfg: ExtractConfig):
    """HandLandmarker em modo VIDEO (dá pra usar com `with`)."""
    import mediapipe as mp

    path = Path(cfg.model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"model asset not found: {path}\n"
            "  Download it once with:\n"
            "    curl -L -o mediapipe/hand_landmarker.task https://storage.googleapis"
            ".com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
            "hand_landmarker.task"
        )
    if "holistic" in path.name.lower():
        raise ValueError(
            f"{path.name} is a Holistic bundle, but this stage uses HandLandmarker.\n"
            "  The Tasks Python API has no HolisticLandmarker (verified on "
            "mediapipe 0.10.x), and Stage 1 is single-hand by design (see §4 of the\n"
            "  architecture doc). Pass --model-path mediapipe/hand_landmarker.task\n"
            "  Keep the holistic bundle for Stage 2 (two-handed continuous signs)."
        )

    base = mp.tasks.BaseOptions(model_asset_path=cfg.model_path)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=cfg.num_hands,
        min_hand_detection_confidence=cfg.min_hand_detection_confidence,
        min_hand_presence_confidence=cfg.min_hand_presence_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


MANIFEST_FIELDS = (
    "clip_id", "npz_path", "video_path", "label", "label_idx", "signer",
    "n_frames", "fps", "width", "height", "valid_frames", "valid_ratio",
    "majority_hand", "mean_score", "max_gap",
    "lead_gap", "trail_gap", "active_frames", "interior_gap_max", "interior_ratio",
)


def extract_dataset(
    videos_root: str | Path,
    out_dir: str | Path,
    cfg: ExtractConfig,
    *,
    pattern: str = "**/*.mp4",
    parse: "callable[[Path], tuple[str, str]]" = None,
    limit: int | None = None,
) -> Path:
    """extrai todos os clipes de `videos_root` pra `out_dir` e escreve o manifest.csv.

    `parse(path) -> (pessoa, palavra)`. o padrão espera `videos_root/<pessoa>/<palavra>/<clip>.mp4`.
    a coluna de pessoa do manifest é o que permite montar as dobras LOSO sem misturar pessoas.
    """
    videos_root, out_dir = Path(videos_root), Path(out_dir)
    (out_dir / "landmarks").mkdir(parents=True, exist_ok=True)
    parse = parse or _default_parse

    videos = sorted(videos_root.glob(pattern))
    if not videos:
        raise FileNotFoundError(f"no videos matching {pattern!r} under {videos_root}")

    # o vocabulário sai de TODOS os vídeos antes do --limit, pro label_idx ser igual no teste e no completo
    labels = sort_labels({parse(v)[1] for v in videos})
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    if limit and limit < len(videos):
        # pega vídeos espalhados, não os N primeiros: os primeiros caem todos na palavra "1"
        # e em poucas pessoas, e o teste rápido serve justamente pra ver as diferenças entre pessoas.
        idx = np.linspace(0, len(videos) - 1, limit).round().astype(int)
        videos = [videos[i] for i in dict.fromkeys(idx.tolist())]
        seen = sorted({parse(v)[0] for v in videos})
        LOG.warning("limit=%d — SUBSET spread across the dataset (signers: %s)",
                    limit, seen)

    manifest_path = out_dir / "manifest.csv"
    n_ok, failures = 0, []
    with open(manifest_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()

        for n, video in enumerate(videos, 1):
            signer, label = parse(video)
            clip_id = f"{signer}__{label}__{video.stem}"
            try:
                # um landmarker NOVO por clipe, não tirar do loop. no modo VIDEO ele guarda o último
                # timestamp e o rastreamento da mão; reaproveitando, o clipe 2 dá erro de timestamp e,
                # contornando isso, a mão do fim de um clipe vazaria pro começo do outro.
                # a API não tem reset. custa ~0,1-0,3 s por clipe.
                with build_landmarker(cfg) as lm:
                    rec = extract_clip(
                        video, lm, cfg, clip_id=clip_id, label=label, signer=signer
                    )
            except Exception as exc:  # um arquivo ruim não pode derrubar a extração inteira
                LOG.error("skipping %s: %s", video, exc)
                failures.append((str(video), str(exc)))
                continue
            n_ok += 1

            npz_path = out_dir / "landmarks" / f"{clip_id}.npz"
            np.savez_compressed(
                npz_path,
                screen=rec.screen,
                world=rec.world if rec.world is not None else np.empty(0),
                detected=rec.detected,
                handedness=rec.handedness,
                scores=rec.scores,
            )
            writer.writerow({
                "clip_id": rec.clip_id,
                "npz_path": str(npz_path.relative_to(out_dir)),
                "video_path": rec.video_path,
                "label": label,
                "label_idx": label_to_idx[label],
                "signer": signer,
                "n_frames": len(rec.detected),
                "fps": round(rec.fps, 3),
                "width": rec.width,
                "height": rec.height,
                "valid_frames": int(rec.detected.sum()),
                "valid_ratio": round(rec.valid_ratio, 4),
                "majority_hand": rec.majority_hand(),
                "mean_score": round(float(np.nanmean(rec.scores)), 4)
                if rec.detected.any() else 0.0,
                "max_gap": int(_longest_gap(rec.detected)),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in _manifest_gap_cols(rec.detected).items()},
            })
            if n % 25 == 0:
                LOG.info("extracted %d/%d clips (%d failed)", n, len(videos),
                         len(failures))

    # se a maioria falhou, tem que ficar claro que não deu certo
    print(f"\n{'=' * 68}")
    print(f"EXTRACTION SUMMARY: {n_ok} extracted, {len(failures)} failed, "
          f"{len(videos)} attempted")
    print("=" * 68)
    if failures:
        kinds: dict[str, int] = {}
        for _, msg in failures:
            kinds[msg.splitlines()[0][:90]] = kinds.get(msg.splitlines()[0][:90], 0) + 1
        print("failure reasons:")
        for msg, c in sorted(kinds.items(), key=lambda kv: -kv[1]):
            print(f"  {c:>5}x  {msg}")
        if len(failures) > 0.2 * len(videos):
            print("\n  !! more than 20% of clips failed — the cache is NOT usable.")
            print("     Fix the cause above before moving on; do not train on this.")
    LOG.info("manifest written: %s", manifest_path)
    return manifest_path


def _default_parse(path: Path) -> tuple[str, str]:
    """`.../<pessoa>/<palavra>/<clip>.mp4` -> ("pessoa", "palavra")."""
    return path.parent.parent.name, path.parent.name


def sort_labels(labels) -> list[str]:
    """ordem natural: 1, 2, ..., 10 em vez de 1, 10, 11, 2.
    não muda o treino, mas deixa matriz de confusão e gráficos na ordem das pastas.
    """
    labels = list(labels)
    if all(l.isdigit() for l in labels):
        return sorted(labels, key=int)
    return sorted(labels)


def path_parser(signer_regex: str = r"pessoa\d+", label_from: str = "parent"):
    """monta um `parse(path) -> (pessoa, palavra)` pra estrutura de pastas.

    padrão: `.../videos/<palavra>/pessoa1video1-01.mp4`
      palavra = nome da pasta ("1", "2", ...)
      pessoa  = primeiro match do regex no nome do arquivo ("pessoa1")

    errar a pessoa é o pior erro silencioso: as dobras LOSO deixam de separar as pessoas e
    todo resultado fica inflado. rodar o --dry-run antes e conferir a tabela.
    """
    rx = re.compile(signer_regex, re.IGNORECASE)
    if label_from not in ("parent", "grandparent", "stem"):
        raise ValueError("label_from must be 'parent', 'grandparent' or 'stem'")

    def parse(path: Path) -> tuple[str, str]:
        m = rx.search(path.stem)
        signer = m.group(0).lower() if m else "UNKNOWN"
        if label_from == "parent":
            label = path.parent.name
        elif label_from == "grandparent":
            label = path.parent.parent.name
        else:
            label = path.stem
        return signer, label

    return parse


def preview_parse(
    videos_root: str | Path,
    parse,
    *,
    pattern: str = "**/*.mp4",
    n_examples: int = 8,
) -> dict:
    """teste sem extrair: mostra como os caminhos viram (pessoa, palavra) e confere o balanço.

    com 4 pessoas x 26 palavras x 10 repetições, toda célula (pessoa, palavra) tem que ter o
    mesmo número de clipes. se não tiver, ou o parse tá errado, ou falta arquivo.
    """
    videos_root = Path(videos_root)
    videos = sorted(videos_root.glob(pattern))
    if not videos:
        raise FileNotFoundError(f"no videos matching {pattern!r} under {videos_root}")

    print(f"found {len(videos)} videos under {videos_root}\n")
    print(f"{'file':<44} {'signer':<12} {'label'}")
    print("-" * 70)
    step = max(1, len(videos) // n_examples)
    for v in videos[::step][:n_examples]:
        s, l = parse(v)
        print(f"{str(v.relative_to(videos_root)):<44} {s:<12} {l}")

    cells: dict[tuple[str, str], list[str]] = {}
    signers, labels = set(), set()
    for v in videos:
        s, l = parse(v)
        cells.setdefault((s, l), []).append(v.stem)
        signers.add(s)
        labels.add(l)

    counts = sorted(len(v) for v in cells.values())
    shown = sort_labels(labels)
    print(f"\nsigners ({len(signers)}): {sorted(signers)}")
    print(f"labels  ({len(labels)}): {shown if len(shown) <= 40 else shown[:20] + ['...'] + shown[-5:]}")
    print(f"cells (signer x label): {len(cells)} of {len(signers) * len(labels)} possible")
    print(f"clips per cell: min={counts[0]} max={counts[-1]}")

    # o "-12" no fim de "pessoa1video9-12.mp4" repete o nº da pasta: se bater em todos os
    # arquivos, o rótulo fica confirmado por uma segunda fonte.
    agree = total = 0
    for v in videos:
        m = re.search(r"-(\d+)$", v.stem)
        if not m:
            continue
        total += 1
        _, lab = parse(v)
        if lab.isdigit() and int(m.group(1)) == int(lab):
            agree += 1
    if total:
        print(f"filename suffix '-NN' vs label: {agree}/{total} agree"
              f" ({'confirmed' if agree == total else 'MISMATCH — check --label-from'})")

    # erros que impedem a extração (o parse está errado)
    fatal = []
    if "UNKNOWN" in signers:
        n_bad = len(cells.get(("UNKNOWN", ""), [])) or sum(
            len(c) for (s, _), c in cells.items() if s == "UNKNOWN")
        fatal.append(f"{n_bad} files did not match the signer regex -> signer='UNKNOWN'")
    if len(signers) < 2:
        fatal.append("fewer than 2 signers parsed — LOSO is impossible")
    if counts[-1] == 1:
        fatal.append("every (signer, label) cell has exactly 1 clip — `label` is almost "
                     "certainly parsing the clip name instead of the class "
                     "(check --label-from)")
    if len(labels) > max(4, len(videos) // 4):
        fatal.append(f"{len(labels)} labels for {len(videos)} videos — suspiciously "
                     "many classes (check --label-from)")

    # avisos: o parse está certo, só faltam arquivos
    expected = counts[-1]
    short = {k: v for k, v in cells.items() if len(v) < expected}
    missing = sum(expected - len(v) for v in short.values())

    for msg in fatal:
        print(f"\n  !! {msg}")

    if short and not fatal:
        pct = 100.0 * missing / (len(cells) * expected)
        print(f"\n  ~ {len(short)} of {len(cells)} cells are short — "
              f"{missing} clips missing ({pct:.1f}% of a fully balanced design).")
        print("    The parse is fine; these files are simply not on disk.")
        for (s, l), stems in sorted(short.items()):
            print(f"      signer={s} label={l}: {len(stems)}/{expected} — present: "
                  f"{sorted(stems)}")
        if pct < 5.0:
            print("\n    Below 5% — safe to proceed. LOSO stays valid; classes are")
            print("    marginally imbalanced, which label smoothing already absorbs.")
        else:
            print("\n    Above 5% — worth finding out why before extracting.")

    ok_to_extract = not fatal
    print("\nparse looks consistent" if ok_to_extract and not short
          else "\nparse is correct — dataset has small gaps, safe to proceed" if ok_to_extract
          else "\nFIX THE PARSE BEFORE EXTRACTING")
    return {"n_videos": len(videos), "signers": sorted(signers),
            "labels": sort_labels(labels), "balanced": not short,
            "ok_to_extract": ok_to_extract, "missing": missing}


def _longest_gap(detected: np.ndarray) -> int:
    """maior sequência de frames seguidos sem mão."""
    longest = run = 0
    for ok in detected:
        run = 0 if ok else run + 1
        longest = max(longest, run)
    return longest


def _manifest_gap_cols(detected: np.ndarray) -> dict:
    g = gap_profile(detected)
    return {
        "lead_gap": g["lead"],
        "trail_gap": g["trail"],
        "active_frames": g["active"],
        "interior_gap_max": g["interior_max"],
        "interior_ratio": g["interior_ratio"],
    }


def gap_profile(detected: np.ndarray) -> dict:
    """separa os frames sem mão em: do COMEÇO, do FIM e do MEIO.

    - começo/fim: a pessoa ainda não levantou a mão ou já abaixou. não perde nada, só gasta
      quadros, então dá pra cortar.
    - meio: o MediaPipe perdeu a mão DURANTE o sinal. essa é a falha que tira informação,
      e é pra ela que servem o max_gap e a interpolação.
    """
    T = len(detected)
    valid = np.flatnonzero(detected)
    if valid.size == 0:
        return {"lead": T, "trail": 0, "interior_max": 0, "interior_total": 0,
                "active": 0, "interior_ratio": 0.0}
    lead, trail = int(valid[0]), int(T - 1 - valid[-1])
    inner = detected[valid[0]: valid[-1] + 1]
    return {
        "lead": lead,
        "trail": trail,
        "interior_max": _longest_gap(inner),
        "interior_total": int((~inner).sum()),
        "active": int(inner.size),
        "interior_ratio": float((~inner).sum() / max(inner.size, 1)),
    }


def timeline_str(detected: np.ndarray, width: int = 68) -> str:
    """linha em ASCII mostrando onde a mão foi detectada ao longo do clipe."""
    T = len(detected)
    edges = np.linspace(0, T, width + 1).astype(int)
    out = []
    for a, b in zip(edges, edges[1:]):
        chunk = detected[a:max(b, a + 1)]
        frac = chunk.mean() if chunk.size else 0.0
        out.append("#" if frac > 0.99 else "+" if frac >= 0.5 else "." if frac > 0 else " ")
    return "".join(out)


def report_extraction(manifest_path: str | Path) -> dict:
    """imprime os diagnósticos pra conferir antes de treinar: se tem mão esquerda e direita
    misturadas (precisa espelhar?) e quanto o tracking falha.
    """
    rows = read_manifest(manifest_path)
    hands: dict[str, int] = {}
    per_signer: dict[str, dict[str, int]] = {}
    for r in rows:
        h = r["majority_hand"]
        hands[h] = hands.get(h, 0) + 1
        per_signer.setdefault(r["signer"], {}).setdefault(h, 0)
        per_signer[r["signer"]][h] += 1

    ratios = np.array([float(r["valid_ratio"]) for r in rows])
    gaps = np.array([int(r["max_gap"]) for r in rows])
    summary = {
        "n_clips": len(rows),
        "handedness_overall": hands,
        "handedness_per_signer": per_signer,
        "valid_ratio_mean": float(ratios.mean()),
        "valid_ratio_p05": float(np.percentile(ratios, 5)),
        "clips_below_0.5_valid": int((ratios < 0.5).sum()),
        "max_gap_p95": float(np.percentile(gaps, 95)),
        "max_gap_worst": int(gaps.max()),
    }
    for k, v in summary.items():
        print(f"{k:>24}: {v}")

    if len(hands) == 1:
        only = next(iter(hands))
        print(f"\n  -> every clip is '{only}': handedness canonicalization is a no-op."
              "\n     NOTE: MediaPipe's Left/Right assumes a MIRRORED (selfie) image."
              "\n     On a normal third-person recording the physical hand is the"
              "\n     opposite one. This does not affect training — what matters is"
              "\n     that the label is CONSISTENT across clips, and it is. It only"
              "\n     affects how you describe the data in the paper.")
    else:
        # "mão misturada" pode ser duas coisas, e só uma é problema nos dados
        split_signers = [s for s, d in per_signer.items() if len(d) > 1]
        print(f"\n  -> mixed handedness {hands}")
        if split_signers:
            print(f"     UNSTABLE: {split_signers} have clips under BOTH labels.")
            print("     A single person does not change hands mid-dataset, so this is")
            print("     detection instability. Watch those clips in the overlay before")
            print("     trusting them — mirroring will scramble the two groups.")
        else:
            groups: dict[str, list[str]] = {}
            for s, d in per_signer.items():
                groups.setdefault(next(iter(d)), []).append(s)
            print("     Each signer is 100% consistent with itself, so this is a real"
                  "\n     handedness difference between people, not noisy detection:")
            for h, ss in sorted(groups.items()):
                print(f"       {h:<6} -> {sorted(ss)}")
            print("\n     Canonicalization is REQUIRED here, and this is exactly why.")
            print("     Under LOSO the held-out signer may be the only one in their")
            print("     group; without mirroring, the model would meet a coordinate")
            print("     frame it never saw in training and collapse on that fold.")

    # taxa de falha por pessoa: se uma for bem pior (luz, distância, câmera), a dobra dela
    # no LOSO vai ser a ruim. melhor saber antes.
    print("\nvalid_ratio per signer:")
    by_signer: dict[str, list[float]] = {}
    for r in rows:
        by_signer.setdefault(r["signer"], []).append(float(r["valid_ratio"]))
    for s, vals in sorted(by_signer.items()):
        a = np.array(vals)
        print(f"  {s:<12} n={len(a):<5} mean={a.mean():.3f}  min={a.min():.3f}"
              f"  clips<0.5={int((a < 0.5).sum())}")

    # o número que importa: falha DURANTE o sinal, não o tempo parado antes/depois
    # (que o trim_to_active já tira)
    if rows and str(rows[0].get("interior_ratio", "")).strip():
        inter = np.array([float(r["interior_ratio"]) for r in rows])
        nfr = np.array([int(r["n_frames"]) for r in rows])
        act = np.array([int(r["active_frames"]) for r in rows])
        fps_arr = np.array([float(r["fps"]) for r in rows])
        print(f"\nclip length: {nfr.min()}-{nfr.max()} frames "
              f"(median {int(np.median(nfr))}), fps median {np.median(fps_arr):.1f}"
              f" -> {np.median(nfr) / np.median(fps_arr):.1f} s")
        print(f"active segment after trimming: median {int(np.median(act))} frames "
              f"({np.median(act) / np.median(nfr):.0%} of the clip)")
        print(f"INTERIOR dropout: mean {inter.mean():.1%}  p95 {np.percentile(inter, 95):.1%}"
              f"  worst {inter.max():.1%}")
        print(f"clips with interior dropout > 15%: {int((inter > 0.15).sum())}")
        print("\nactive segment per signer (frames):")
        for s in sorted({r["signer"] for r in rows}):
            a = np.array([int(r["active_frames"]) for r in rows if r["signer"] == s])
            f = np.median([float(r["fps"]) for r in rows if r["signer"] == s])
            print(f"  {s:<12} min={a.min():>4} median={int(np.median(a)):>4} "
                  f"max={a.max():>4}  ({np.median(a) / f:.1f} s median)")
        act_all = np.array([int(r["active_frames"]) for r in rows])
        print(f"\nsuggested target_frames: {int(np.percentile(act_all, 50))} active"
              f" frames at the median")
        for tf in (48, 64, 96, 128):
            print(f"  target_frames={tf:>4}: {np.median(act_all) / tf:.1f}x downsample"
                  f"  -> {tf / (np.median(act_all) / np.median([float(r['fps']) for r in rows])):.0f}"
                  f" effective fps")
        print("\nworst 10 clips by INTERIOR dropout (real tracking failure):")
        for r in sorted(rows, key=lambda r: -float(r["interior_ratio"]))[:10]:
            print(f"  {float(r['interior_ratio']):.1%}  interior_gap_max="
                  f"{r['interior_gap_max']:>4}  {r['clip_id']}")

    print("\nworst 10 clips by valid_ratio:")
    for r in sorted(rows, key=lambda r: float(r["valid_ratio"]))[:10]:
        print(f"  {float(r['valid_ratio']):.3f}  gap={r['max_gap']:>4}  {r['clip_id']}")
    return summary


def overlay_clip(
    video_path: str | Path,
    out_path: str | Path,
    cfg: ExtractConfig,
    *,
    max_frames: int | None = None,
) -> Path:
    """desenha os landmarks no vídeo e salva um vídeo anotado.

    valid_ratio = 0,97 só diz que o MediaPipe achou ALGUMA coisa em 97% dos frames, não que
    seguiu a mão certa. assistir um clipe de cada pessoa antes de confiar no manifest.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(out_path)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )

    import mediapipe as mp

    n_det = 0
    det_log: list[bool] = []
    limit = max_frames if max_frames is not None else 10**9
    with build_landmarker(cfg) as lm:
        frame_idx, last_ts = 0, -1
        while frame_idx < limit:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(int(round(frame_idx * 1000.0 / fps)), last_ts + 1)
            last_ts = ts
            res = lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            best = _select_best_hand(res)
            det_log.append(best is not None)
            if best is None:
                cv2.putText(frame, "NO HAND", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            else:
                i, hand_label, score = best
                pts = [(int(l.x * W), int(l.y * H)) for l in res.hand_landmarks[i]]
                for a, b in HAND_BONES:
                    cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
                for j, (x, y) in enumerate(pts):
                    cv2.circle(frame, (x, y), 4, (0, 0, 255) if j == WRIST else (255, 0, 0), -1)
                cv2.putText(frame, f"{hand_label} {score:.2f}  n_hands={len(res.hand_landmarks)}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                n_det += 1
            writer.write(frame)
            frame_idx += 1

    cap.release()
    writer.release()

    det = np.array(det_log, dtype=bool)
    g = gap_profile(det)
    print(f"\n{out_path}")
    print(f"  {frame_idx} frames @ {fps:.1f} fps = {frame_idx / fps:.1f} s, {W}x{H}")
    print(f"  detections: {n_det}/{frame_idx} ({n_det / max(frame_idx, 1):.1%})")
    print(f"\n  timeline (#=tracked  .=partial  ' '=no hand)")
    print(f"  |{timeline_str(det)}|")
    print(f"   0 s{' ' * 60}{frame_idx / fps:.1f} s\n")
    print(f"  leading dead frames : {g['lead']:>4}  ({g['lead'] / fps:.1f} s before"
          " the hand appears)")
    print(f"  trailing dead frames: {g['trail']:>4}  ({g['trail'] / fps:.1f} s after"
          " it leaves)")
    print(f"  active segment      : {g['active']:>4} frames")
    print(f"  INTERIOR dropout    : {g['interior_total']:>4} frames "
          f"({g['interior_ratio']:.1%} of the active segment), "
          f"longest run = {g['interior_max']}")
    if g["interior_ratio"] > 0.15:
        print("\n  ! interior dropout above 15% — real tracking failure during signing.")
        print("    Watch those moments in the video before trusting this clip.")
    else:
        print("\n  interior dropout is low — most misses are dead time at the edges,")
        print("  which `trim_to_active` removes at training time.")
    return out_path


def read_manifest(manifest_path: str | Path) -> list[dict]:
    with open(manifest_path, newline="") as fh:
        return list(csv.DictReader(fh))


# ==========================================================================
# etapa 2: preenchimento de falhas + normalização
# ==========================================================================

def interpolate_gaps(
    seq: np.ndarray,
    detected: np.ndarray,
    *,
    max_gap: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """preenche os frames sem mão com interpolação linear no tempo.

    devolve `(filled, filled_mask, interpolated_mask)`.

    não apago os frames ruins (`seq[detected]`) porque isso muda o tempo: um buraco de 20 frames
    vira um corte seco, a velocidade na emenda fica errada e a posição no transformer deixa de
    corresponder ao tempo real. buracos curtos são interpolados; os longos também, mas ficam
    marcados como não confiáveis.

    no começo e no fim não tem valor dos dois lados, então repete o mais próximo.
    """
    T = seq.shape[0]
    filled = seq.astype(np.float32, copy=True)
    valid_idx = np.flatnonzero(detected)
    interpolated = np.zeros(T, dtype=bool)

    if valid_idx.size == 0:
        return filled, np.zeros(T, dtype=bool), interpolated
    if valid_idx.size == T:
        return filled, detected.copy(), interpolated

    flat = filled.reshape(T, -1)
    grid = np.arange(T)
    for c in range(flat.shape[1]):
        flat[:, c] = np.interp(grid, valid_idx, flat[valid_idx, c])
    filled = flat.reshape(seq.shape)
    interpolated = ~detected

    # buracos maiores que max_gap são interpolados mas marcados como não confiáveis
    reliable = detected.copy()
    run_start = None
    for t in range(T + 1):
        is_gap = t < T and not detected[t]
        if is_gap and run_start is None:
            run_start = t
        elif not is_gap and run_start is not None:
            if (t - run_start) <= max_gap:
                reliable[run_start:t] = True  # buraco curto: confia na interpolação
            run_start = None
    # as pontas extrapoladas nunca são confiáveis, é só repetição
    reliable[: valid_idx[0]] = False
    reliable[valid_idx[-1] + 1 :] = False
    return filled, reliable, interpolated


def trim_to_active_segment(
    seq: np.ndarray, detected: np.ndarray, *, pad: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """corta os frames do começo e do fim onde a mão nunca apareceu.

    não contradiz o "não apagar frames": isso vale pro MEIO do clipe. cortar as pontas só muda
    onde ele começa e termina, cada frame continua com os vizinhos certos.

    com ~280 frames e 1/5 disso parado antes de levantar a mão, reamostrar pra 64 gastaria
    ~14 posições com tempo morto. cortando antes, as 64 caem no sinal.
    """
    valid = np.flatnonzero(detected)
    if valid.size == 0:
        return seq, detected
    a = max(0, int(valid[0]) - pad)
    b = min(len(detected), int(valid[-1]) + 1 + pad)
    return seq[a:b], detected[a:b]


@dataclass(frozen=True)
class NormConfig:
    # "triangle" (padrão) | "bone" (escala antiga, pra comparar) | "bbox" | "none"
    scale_mode: str = "triangle"
    per_frame_scale: bool = False  # False = um valor só (mediana) por clipe
    canonicalize_rotation: bool = False
    eps: float = 1e-6
    min_frontal: float = 0.5  # frontalidade mínima pro quadro entrar na mediana
    min_frontal_frames: int = 5  # com menos quadros que isso, usa todos
    causal_window: int = 0  # 0 = mediana do clipe inteiro (offline)
                                    # N > 0 = mediana dos últimos N quadros (tempo real)


def palm_triangle(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """por quadro: (perímetro/3 do triângulo pulso-indicador-mínimo em 3D,
    frontalidade |n_z|/|n| da normal da palma; 1 = palma virada pra câmera).
    nos dados reais, 92% dos quadros têm frontalidade >= 0,5.
    """
    w, i, p = (seq[:, j, :] for j in SCALE_TRIANGLE)
    perim = (np.linalg.norm(i - p, axis=-1) + np.linalg.norm(w - i, axis=-1)
             + np.linalg.norm(w - p, axis=-1)) / 3.0
    n = np.cross(i - w, p - w)
    frontal = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=-1) + 1e-8)
    return perim.astype(np.float32), frontal.astype(np.float32)


def _scale_per_frame(seq: np.ndarray, cfg: NormConfig) -> tuple[np.ndarray, np.ndarray]:
    """escala por quadro e quais quadros podem entrar na mediana."""
    ok = np.isfinite(seq).all(axis=(1, 2))
    if cfg.scale_mode == "triangle":
        per_frame, frontal = palm_triangle(seq)
        elig = ok & (frontal >= cfg.min_frontal)
        if elig.sum() < cfg.min_frontal_frames:
            elig = ok
    elif cfg.scale_mode == "bone":
        a, b = SCALE_BONE
        per_frame = np.linalg.norm(seq[:, a, :] - seq[:, b, :], axis=-1)
        elig = ok
    elif cfg.scale_mode == "bbox":
        c = seq - seq[:, WRIST:WRIST + 1, :]
        per_frame = np.linalg.norm(c.max(axis=1) - c.min(axis=1), axis=-1)
        elig = ok
    else:
        raise ValueError(f"unknown scale_mode {cfg.scale_mode!r}")
    elig = elig & np.isfinite(per_frame) & (per_frame > cfg.eps)
    return per_frame, elig


def causal_scale(per_frame: np.ndarray, elig: np.ndarray, window: int,
                 fallback: float) -> np.ndarray:
    """mediana dos últimos `window` quadros válidos, olhando só pro passado.
    antes do primeiro quadro válido usa o `fallback` (calibração da sessão).
    """
    out = np.empty(len(per_frame), dtype=np.float32)
    buf: list[float] = []
    for t in range(len(per_frame)):
        if elig[t]:
            buf.append(float(per_frame[t]))
        out[t] = np.median(buf[-window:]) if buf else fallback
    return out


def clip_scale(seq: np.ndarray, cfg: NormConfig = NormConfig()) -> np.ndarray:
    """escala usada na normalização, (T,): o mesmo valor em todos os quadros (offline)
    ou a mediana causal (tempo real).
    """
    T = seq.shape[0]
    if cfg.scale_mode == "none":
        return np.ones(T, dtype=np.float32)
    per_frame, elig = _scale_per_frame(seq, cfg)
    med = float(np.median(per_frame[elig])) if elig.any() else 1.0
    if cfg.per_frame_scale:
        s = np.where(elig, per_frame, med)
    elif cfg.causal_window > 0:
        s = causal_scale(per_frame, elig, cfg.causal_window, fallback=med)
    else:
        s = np.full(T, med)
    return np.where(np.abs(s) < cfg.eps, 1.0, s).astype(np.float32)


def append_trajectory(normed: np.ndarray, filled: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """(T,21,3) normalizado + posição do pulso ANTES de centralizar -> (T,22,3).

    o ponto TRAJ guarda a posição do pulso / escala. a feature final é a diferença entre quadros
    (velocidade): não importa onde a pessoa está no vídeo, só como a mão se mexeu.
    é isso que separa Z de D parado, ou J de I.
    """
    traj = filled[:, WRIST, :] / scale[:, None]
    return np.concatenate([normed, traj[:, None, :].astype(np.float32)], axis=1)


def normalize_sequence(seq: np.ndarray, cfg: NormConfig = NormConfig(),
                       return_scale: bool = False):
    """centraliza no pulso e normaliza a escala de uma sequência (T, 21, 3).

    a escolha da escala importa: a diagonal da caixa e a distância máxima ao pulso dependem da
    forma da mão (punho fechado tem caixa pequena e ficaria parecido com mão aberta). a largura
    da palma quase não muda com a forma, mas encolhe quando a palma vira de lado. por isso o
    padrão é o triângulo dos metacarpos, medido só nos quadros de frente (ver `palm_triangle`).

    per_frame_scale=False usa a mediana do clipe: um valor só tira a distância da câmera sem
    jogar ruído quadro a quadro na trajetória. return_scale=True devolve também a escala (T,)
    pro `append_trajectory`.
    """
    pts = np.asarray(seq, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[1] != N_LANDMARKS:
        raise ValueError(f"expected (T, {N_LANDMARKS}, C), got {pts.shape}")

    scale = clip_scale(pts, cfg)
    scaled = (pts - pts[:, WRIST : WRIST + 1, :]) / scale[:, None, None]

    if cfg.canonicalize_rotation:
        scaled = _canonicalize_roll(scaled, cfg.eps)
    scaled = scaled.astype(np.float32)
    return (scaled, scale) if return_scale else scaled


def _canonicalize_roll(seq: np.ndarray, eps: float) -> np.ndarray:
    """gira no plano da imagem pro vetor pulso -> MIDDLE_MCP apontar pra cima (-y).

    desligado de propósito: em LIBRAS a rotação da mão diferencia letras. tirar a rotação deixa
    o modelo mais robusto à câmera torta, mas pode juntar duas letras. testar no LOSO antes de ligar.
    """
    seq = seq[:, :N_LANDMARKS]
    v = seq[:, MIDDLE_MCP, :2]
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm = np.where(norm < eps, 1.0, norm)
    # resolve R(theta) @ v = (0, -|v|) com R = [[c, -s], [s, c]]:
    #   c*vx - s*vy = 0        ->  c = k*vy, s = k*vx
    #   s*vx + c*vy = -|v|     ->  k = -1/|v|
    cos_t, sin_t = (-v[:, 1:2] / norm), (-v[:, 0:1] / norm)
    out = seq.copy()
    x, y = seq[..., 0], seq[..., 1]
    out[..., 0] = cos_t * x - sin_t * y
    out[..., 1] = sin_t * x + cos_t * y
    return out


def canonicalize_handedness(
    seq: np.ndarray, detected_hand: str, target_hand: str = "Right"
) -> np.ndarray:
    """espelha o x pra todos os clipes ficarem no mesmo referencial de mão.

    não é o flip horizontal de augmentation (que inventa formas de mão que não existem): só leva
    quem sinaliza com a esquerda pro referencial da direita. com 4 pessoas, aprender os dois
    lados pelos dados seria desperdício.

    aplicar DEPOIS de centralizar no pulso (espelha em volta do pulso, não da borda).
    """
    if detected_hand == "none" or detected_hand == target_hand:
        return seq
    out = seq.copy()
    out[..., 0] *= -1.0
    return out


# ==========================================================================
# etapa 3: operações no tempo + augmentation (só no treino)
# ==========================================================================

def temporal_resample(seq: np.ndarray, target_frames: int) -> np.ndarray:
    """reamostra (T, ...) pra exatamente `target_frames` com interpolação linear.
    não uso o scipy.ndimage.zoom porque o tamanho de saída dele às vezes erra por 1.
    esta versão mantém o primeiro e o último quadro.
    """
    T = seq.shape[0]
    if T == target_frames:
        return seq.astype(np.float32, copy=True)
    if T == 1:
        return np.repeat(seq.astype(np.float32), target_frames, axis=0)

    pos = np.linspace(0.0, T - 1.0, target_frames, dtype=np.float32)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo).reshape((-1,) + (1,) * (seq.ndim - 1)).astype(np.float32)
    return (seq[lo] * (1.0 - w) + seq[hi] * w).astype(np.float32)


def random_temporal_crop(
    seq: np.ndarray, rng: np.random.Generator, min_ratio: float = 0.8
) -> np.ndarray:
    """corta um trecho contínuo aleatório, com pelo menos `min_ratio` do clipe.
    cortar antes e reamostrar depois é o que faz isso virar mudança de velocidade, e não truncamento.
    (versão antiga; o padrão agora é o safe_temporal_crop)
    """
    T = seq.shape[0]
    crop_len = int(round(T * rng.uniform(min_ratio, 1.0)))
    crop_len = max(2, min(T, crop_len))
    if crop_len == T:
        return seq
    start = int(rng.integers(0, T - crop_len + 1))
    return seq[start : start + crop_len]


def _smooth_time(arr: np.ndarray, k: int) -> np.ndarray:
    """média móvel de k quadros no tempo, repetindo as bordas."""
    if k <= 1:
        return arr
    flat = arr.reshape(arr.shape[0], -1)
    padded = np.concatenate([np.repeat(flat[:1], k // 2, 0), flat,
                             np.repeat(flat[-1:], k - 1 - k // 2, 0)])
    ker = np.ones(k) / k
    out = np.stack([np.convolve(padded[:, j], ker, mode="valid")
                    for j in range(flat.shape[1])], axis=1)
    return out.reshape(arr.shape)


def motion_energy(seq: np.ndarray, smooth: int = 5) -> np.ndarray:
    """velocidade do pulso + velocidade média dos dedos, em larguras de palma por quadro.

    só x e y: o z do MediaPipe é estimado com uma câmera só e o ruído dele dominaria.
    as posições são suavizadas antes de derivar. sem o ponto TRAJ, usa só os dedos.
    """
    rel = _smooth_time(seq[:, :N_LANDMARKS, :2], smooth)
    e = np.linalg.norm(np.diff(rel, axis=0, prepend=rel[:1]), axis=-1).mean(axis=1)
    if seq.shape[1] > TRAJ:
        wp = _smooth_time(seq[:, TRAJ, :2], smooth)
        e = e + np.linalg.norm(np.diff(wp, axis=0, prepend=wp[:1]), axis=-1)
    return e


def letter_span(seq: np.ndarray, hold_thresh: float = 0.10, min_run: int = 3,
                smooth: int = 5) -> tuple[int, int]:
    """intervalo [a0, a1) onde estão as letras: do primeiro ao último trecho em que a mão fica
    parada (energia < hold_thresh por min_run quadros seguidos).

    depois do corte por detecção, o clipe começa com a mão SUBINDO e termina com ela DESCENDO
    (energia ~0,33 contra ~0,09 nas letras, a 30 fps). só essas pontas podem ser cortadas.
    se não tiver nenhum trecho parado (~6% dos clipes), devolve o clipe inteiro.
    """
    T = seq.shape[0]
    e = motion_energy(seq, smooth)
    hold = (e < hold_thresh).astype(int)
    if T < min_run:
        return 0, T
    starts = np.flatnonzero(np.convolve(hold, np.ones(min_run, dtype=int), mode="valid") == min_run)
    if starts.size == 0:
        return 0, T
    return int(starts[0]), int(starts[-1] + min_run)


def safe_temporal_crop(seq: np.ndarray, rng: np.random.Generator, min_ratio: float = 0.8,
                       span: tuple[int, int] | None = None) -> np.ndarray:
    """igual ao `random_temporal_crop`, mas só corta FORA do `span` (letter_span).
    na CTC o rótulo é a palavra inteira: cortar a 1ª letra e manter o rótulo ensina o modelo a
    escrever uma letra que não está no vídeo.
    """
    T = seq.shape[0]
    a0, a1 = span if span is not None else letter_span(seq)
    budget = int(round((1.0 - min_ratio) * T))
    left = int(rng.integers(0, min(a0, budget) + 1))
    right = int(rng.integers(0, min(T - a1, budget - left) + 1))
    out = seq[left:T - right]
    return out if out.shape[0] >= 2 else seq


def lead_rest(seq: np.ndarray, n: int) -> np.ndarray:
    """coloca n cópias do primeiro quadro no começo (mão parada antes de começar).

    com posição absoluta, todo clipe começa com a mão subindo mais ou menos na mesma posição;
    em tempo real a palavra pode começar em qualquer ponto, então o modelo não pode depender
    disso. a velocidade da trajetória fica zero nesse trecho, como num repouso.
    """
    if n <= 0:
        return seq
    return np.concatenate([np.repeat(seq[:1], n, axis=0), seq], axis=0)


def random_time_warp(
    seq: np.ndarray, rng: np.random.Generator, n_knots: int = 4, sigma: float = 0.15
) -> np.ndarray:
    """muda a velocidade de forma não uniforme, com um mapa de tempo aleatório (sempre crescente).
    crop + reamostragem só muda a velocidade geral; na vida real a pessoa acelera e segura cada letra.
    """
    T = seq.shape[0]
    if T < 3:
        return seq
    knots = np.linspace(0, T - 1, n_knots + 2)
    offsets = rng.normal(0.0, sigma * (T / (n_knots + 1)), size=knots.shape)
    offsets[0] = offsets[-1] = 0.0
    warped = np.sort(np.clip(knots + offsets, 0, T - 1))
    src = np.interp(np.arange(T), knots, warped)
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo).reshape((-1,) + (1,) * (seq.ndim - 1)).astype(np.float32)
    return (seq[lo] * (1 - w) + seq[hi] * w).astype(np.float32)


def random_rotation(
    seq: np.ndarray, rng: np.random.Generator, max_deg: tuple[float, float, float]
) -> np.ndarray:
    """rotação 3D pequena em volta do pulso (os dados já estão centrados nele).

    simula o que muda de verdade entre gravações: ângulo da câmera e do antebraço.
    ângulos pequenos (até ~12°) pra não girar uma letra até virar outra.
    """
    rx, ry, rz = (math.radians(rng.uniform(-m, m)) for m in max_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return seq @ (Rz @ Ry @ Rx).T


def random_scale_shift(
    seq: np.ndarray,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.9, 1.1),
    shift_std: float = 0.02,
) -> np.ndarray:
    scale = np.float32(rng.uniform(*scale_range))
    shift = rng.normal(0.0, shift_std, size=(1, 1, seq.shape[-1])).astype(np.float32)
    out = seq * scale
    # o shift simula erro de centralização: vale pros 21 landmarks, não pra trajetória
    # (que vira diferença e não muda com deslocamento).
    out[:, :N_LANDMARKS] += shift
    return out


def joint_gaussian_jitter(
    seq: np.ndarray, rng: np.random.Generator, sigma_xy: float = 0.02, sigma_z: float = 0.04,
    sigma_traj: float = 0.005,
) -> np.ndarray:
    """ruído por coordenada, com mais ruído no z que no x/y (o z do MediaPipe é bem menos preciso).
    os sigmas estão em larguras de palma, por isso a normalização tem que rodar antes.
    """
    noise = rng.normal(0.0, 1.0, size=seq.shape).astype(np.float32)
    scale = np.array([sigma_xy, sigma_xy, sigma_z], dtype=np.float32)[: seq.shape[-1]]
    out = seq + noise * scale
    if seq.shape[1] > TRAJ:
        # na trajetória, ruído de posição vira ruído de velocidade (×√2); o sigma dos
        # dedos (0,02 palma) seria do tamanho do próprio movimento.
        out[:, TRAJ] = seq[:, TRAJ] + noise[:, TRAJ] * sigma_traj
    return out


def random_frame_dropout(
    seq: np.ndarray, rng: np.random.Generator, p: float = 0.05, max_gap: int = 4
) -> np.ndarray:
    """apaga trechos curtos aleatórios e interpola de novo.
    simula o que o MediaPipe faz em movimento rápido e quando os dedos se escondem.
    """
    T = seq.shape[0]
    keep = np.ones(T, dtype=bool)
    for t in range(T):
        if rng.random() < p:
            g = int(rng.integers(1, max_gap + 1))
            keep[t : t + g] = False
    if keep.all() or keep.sum() < 2:
        return seq
    filled, _, _ = interpolate_gaps(seq, keep, max_gap=T)
    return filled


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool = True
    crop_min_ratio: float = 0.8
    safe_crop: bool = True  # False = crop antigo (só pra comparar)
    hold_thresh: float = 0.10  # calibrado nos dados reais a 30 fps
    time_warp_prob: float = 0.5
    rotation_deg: tuple[float, float, float] = (8.0, 8.0, 12.0)
    scale_range: tuple[float, float] = (0.9, 1.1)
    shift_std: float = 0.02
    sigma_xy: float = 0.02
    sigma_z: float = 0.04
    sigma_traj: float = 0.005  # ruído da trajetória
    frame_dropout_p: float = 0.05
    lead_max: int = 15  # repouso inicial variável (só na CTC)
    concat_p: float = 0.0  # prob. de juntar 2-3 palavras (dataset da CTC);
                                     # só cabe com t_max folgado -> útil com RoPE


def augment(
    seq: np.ndarray,
    rng: np.random.Generator,
    cfg: AugmentConfig,
    target_frames: int | None,
) -> np.ndarray:
    """primeiro as operações no tempo (no clipe com tamanho real), depois as espaciais.

    target_frames=None não reamostra e mantém o tempo real (caminho da CTC).
    aceita (T,21,3) ou (T,22,3) com o ponto da trajetória.
    """
    if not cfg.enabled:
        return temporal_resample(seq, target_frames) if target_frames else seq
    if cfg.safe_crop:
        out = safe_temporal_crop(seq, rng, cfg.crop_min_ratio,
                                 letter_span(seq, cfg.hold_thresh))
    else:
        out = random_temporal_crop(seq, rng, cfg.crop_min_ratio)
    if rng.random() < cfg.time_warp_prob:
        out = random_time_warp(out, rng)
    if cfg.frame_dropout_p > 0:
        out = random_frame_dropout(out, rng, cfg.frame_dropout_p)
    if target_frames is not None:
        out = temporal_resample(out, target_frames)
    elif cfg.lead_max > 0:
        out = lead_rest(out, int(rng.integers(0, cfg.lead_max + 1)))  # repouso inicial
    out = random_rotation(out, rng, cfg.rotation_deg)
    out = random_scale_shift(out, rng, cfg.scale_range, cfg.shift_std)
    out = joint_gaussian_jitter(out, rng, cfg.sigma_xy, cfg.sigma_z, cfg.sigma_traj)
    return out.astype(np.float32)


# ==========================================================================
# monta as features
# ==========================================================================

def build_features(
    seq: np.ndarray, *, use_velocity: bool = False, use_bones: bool = False,
    use_trajectory: bool = True,
) -> np.ndarray:
    """(T, 21|22, 3) -> (T, D), um vetor por quadro pro `input_proj`.

      só os pontos   -> D = 63
      + trajetória   -> D = 66   (velocidade do pulso; padrão se tiver o ponto TRAJ)
      + velocidade   -> +63
      + ossos        -> +60

    a ordem é fixa: forma (63) | trajetória (3) | velocidade (63) | ossos (60).
    se mudar D, o input_proj do modelo muda junto.
    """
    traj = seq[:, TRAJ] if seq.shape[1] > TRAJ else None
    seq = seq[:, :N_LANDMARKS]
    parts = [seq.reshape(seq.shape[0], -1)]
    if use_trajectory:
        if traj is None:
            raise ValueError("use_trajectory=True mas a sequência não tem o ponto TRAJ")
        parts.append(np.diff(traj, axis=0, prepend=traj[:1]))
    if use_velocity:
        vel = np.diff(seq, axis=0, prepend=seq[:1])
        parts.append(vel.reshape(seq.shape[0], -1))
    if use_bones:
        parent = np.array([p for p, _ in HAND_BONES])
        child = np.array([c for _, c in HAND_BONES])
        bones = seq[:, child, :] - seq[:, parent, :]
        parts.append(bones.reshape(seq.shape[0], -1))
    return np.concatenate(parts, axis=-1).astype(np.float32)


# ==========================================================================
# etapa 4: datasets + LOSO
# ==========================================================================

@dataclass
class PipelineConfig:
    target_frames: int = 64  # max_len do modelo de classificação antigo
    norm: NormConfig = field(default_factory=NormConfig)
    aug: AugmentConfig = field(default_factory=AugmentConfig)
    max_gap: int = 8
    min_valid_ratio: float = 0.3  # descarta clipes em que o extrator quase não achou a mão
    trim_to_active: bool = True  # corta os frames sem mão do começo e do fim
    trim_pad: int = 2  # deixa uns frames antes da mão aparecer
    # None = usa a mão da maioria do dataset. fixar "Right" espelharia tudo num dataset só
    # de "Left": não estraga, mas não serve pra nada e não bate com o vídeo do overlay.
    canonical_hand: str | None = None
    use_world_landmarks: bool = False
    use_velocity: bool = False
    use_bones: bool = False
    use_trajectory: bool = True  # velocidade do pulso
    # os vídeos são todos 60 fps; a 30 fps uma letra ainda tem ~13 quadros (o máximo de
    # letras + repetidas é 10) e o T cai pela metade. None = mantém o fps original.
    target_fps: float | None = 30.0
    # teto do T na CTC (pad + máscara), já em target_fps. p95 real = 151.
    # acima disso o clipe é REAMOSTRADO, nunca truncado.
    t_max: int = 160
    seed: int = 1337

    @property
    def feature_dim(self) -> int:
        d = N_LANDMARKS * 3
        return (d + (3 if self.use_trajectory else 0) + (d if self.use_velocity else 0)
                + (len(HAND_BONES) * 3 if self.use_bones else 0))


def process_clip(
    raw: np.ndarray,
    detected: np.ndarray,
    majority_hand: str,
    cfg: PipelineConfig,
    *,
    rng: np.random.Generator | None = None,
    train: bool = False,
    resample: bool = True,
    canonical_hand: str | None = None,
    fps: float | None = None,
) -> np.ndarray:
    """brutos (T,21,3) + máscara de detecção -> (target_frames ou T', feature_dim).

    resample=False mantém o tamanho real (caminho da CTC).
    `fps` = fps do vídeo (do manifest); com cfg.target_fps o clipe é reamostrado pra essa taxa
    logo depois do corte.
    """
    tgt = cfg.target_frames if resample else None
    if cfg.trim_to_active:
        raw, detected = trim_to_active_segment(raw, detected, pad=cfg.trim_pad)
    filled, _, _ = interpolate_gaps(raw, detected, max_gap=cfg.max_gap)
    if cfg.target_fps and fps and abs(fps - cfg.target_fps) > 1e-3:  # 60 -> 30 fps
        filled = temporal_resample(filled, max(2, int(round(len(filled) * cfg.target_fps / fps))))
    normed, scale = normalize_sequence(filled, cfg.norm, return_scale=True)
    if cfg.use_trajectory:
        normed = append_trajectory(normed, filled, scale)  # ponto da trajetória
    target = canonical_hand or cfg.canonical_hand
    if target:
        normed = canonicalize_handedness(normed, majority_hand, target)
    if train and cfg.aug.enabled:
        seq = augment(normed, rng or np.random.default_rng(), cfg.aug, tgt)
    elif tgt is not None:
        seq = temporal_resample(normed, tgt)
    else:
        seq = normed
    return build_features(seq, use_velocity=cfg.use_velocity, use_bones=cfg.use_bones,
                          use_trajectory=cfg.use_trajectory)


def loso_folds(rows: Sequence[dict]) -> Iterator[tuple[str, list[int], list[int]]]:
    """dobras deixando uma pessoa de fora: (pessoa_de_teste, idx_treino, idx_teste).
    com 4 pessoas são 4 dobras; reportar média ± desvio, não só a média.
    """
    signers = sorted({r["signer"] for r in rows})
    for held in signers:
        train = [i for i, r in enumerate(rows) if r["signer"] != held]
        test = [i for i, r in enumerate(rows) if r["signer"] == held]
        yield held, train, test


def stratified_signer_dependent_split(
    rows: Sequence[dict], rng: np.random.Generator, test_frac: float = 0.2
) -> tuple[list[int], list[int]]:
    """split secundário com a mesma pessoa no treino e no teste, estratificado por (pessoa, palavra)."""
    buckets: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(rows):
        buckets.setdefault((r["signer"], r["label"]), []).append(i)
    train, test = [], []
    for idx in buckets.values():
        idx = list(idx)
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * test_frac)))
        test += idx[:k]
        train += idx[k:]
    return sorted(train), sorted(test)


try:  # torch é opcional: as etapas 1-3 não precisam
    import torch
    from torch.utils.data import Dataset

    class FingerspellingDataset(Dataset):
        """devolve (features, label, padding_mask) pro modelo de classificação.

        com resample=True todos os clipes têm o mesmo tamanho e a máscara é toda False.
        resample=False mantém a duração real (pad + máscara), que é o que a CTC precisa;
        o CTCFingerspellingDataset usa assim.
        """

        def __init__(
            self,
            manifest_path: str | Path,
            cfg: PipelineConfig,
            *,
            indices: Sequence[int] | None = None,
            train: bool = False,
            resample: bool = True,
        ):
            self.root = Path(manifest_path).parent
            all_rows = read_manifest(manifest_path)
            keep = [
                i for i, r in enumerate(all_rows)
                if float(r["valid_ratio"]) >= cfg.min_valid_ratio
            ]
            dropped = len(all_rows) - len(keep)
            if dropped:
                LOG.warning("dropping %d clips below min_valid_ratio", dropped)
            sel = set(keep) & set(indices) if indices is not None else set(keep)
            self.rows = [r for i, r in enumerate(all_rows) if i in sel]
            self.cfg = cfg
            self.train = train
            self.resample = resample
            self._epoch = 0

            # a mão canônica é do DATASET, não da dobra: calculo com todos os clipes do manifest.
            # se fosse por dobra, treino e teste poderiam ficar espelhados diferente.
            if cfg.canonical_hand:
                self.canonical_hand = cfg.canonical_hand
            else:
                votes: dict[str, int] = {}
                for r in all_rows:
                    h = r["majority_hand"]
                    if h != "none":
                        votes[h] = votes.get(h, 0) + 1
                # desempate fixo: num 50/50 o resultado não pode depender da ordem do dict.
                self.canonical_hand = (
                    min(sorted(votes), key=lambda h: -votes[h]) if votes else "Right"
                )
                minority = sum(v for k, v in votes.items() if k != self.canonical_hand)
                if minority:
                    LOG.info("canonical hand = %s; mirroring %d minority clips",
                             self.canonical_hand, minority)

        def set_epoch(self, epoch: int) -> None:
            """chamar a cada época: a augmentation muda, mas dá pra reproduzir."""
            self._epoch = epoch

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int):
            row = self.rows[i]
            with np.load(self.root / row["npz_path"]) as z:
                key = "world" if self.cfg.use_world_landmarks else "screen"
                raw = z[key].astype(np.float32)
                detected = z["detected"].astype(bool)

            rng = np.random.default_rng((self.cfg.seed, self._epoch, i))
            feats = process_clip(
                raw, detected, row["majority_hand"], self.cfg,
                rng=rng, train=self.train, resample=self.resample,
                canonical_hand=self.canonical_hand, fps=_row_fps(row),
            )
            # clipe maior que o max_len do modelo é REAMOSTRADO, não cortado (cortar tira as
            # últimas letras e mantém o rótulo). os menores ganham padding marcado na máscara.
            if feats.shape[0] > self.cfg.target_frames:
                feats = temporal_resample(feats, self.cfg.target_frames)

            T = feats.shape[0]
            pad = self.cfg.target_frames - T
            mask = np.zeros(self.cfg.target_frames, dtype=bool)
            if pad > 0:
                feats = np.pad(feats, ((0, pad), (0, 0)))
                mask[T:] = True

            return (
                torch.from_numpy(feats),
                torch.tensor(int(row["label_idx"]), dtype=torch.long),
                torch.from_numpy(mask),
            )

    def collate(batch):
        """põe a posição do CLS na máscara de padding, igual ao modelo.
        o modelo de classificação coloca um CLS antes da sequência, então a máscara tem que ter
        T+1, senão a atenção fica desalinhada em 1 posição.
        """
        x = torch.stack([b[0] for b in batch])
        y = torch.stack([b[1] for b in batch])
        m = torch.stack([b[2] for b in batch])
        cls_col = torch.zeros(m.size(0), 1, dtype=torch.bool)
        return x, y, torch.cat([cls_col, m], dim=1)

    class CTCFingerspellingDataset(Dataset):
        """dataset da CTC: tamanho real (pad + máscara no collate), alvo = letras.

        cada item: (features (T, D), alvo (U,) com ids 1..26, índice da palavra, palavra).
        T <= cfg.t_max sempre; acima disso o clipe é reamostrado.
        com cfg.aug.concat_p > 0, parte do treino junta 2-3 palavras com um repouso no meio
        (índice da palavra = -100).
        """

        def __init__(self, manifest_path: str | Path, cfg: PipelineConfig, *,
                     indices: Sequence[int] | None = None, train: bool = False):
            import labels as L
            self._base = FingerspellingDataset(manifest_path, cfg, indices=indices,
                                               train=train, resample=False)
            self.cfg, self.train = cfg, train
            self.rows = self._base.rows
            self.words = [L.word_for(r["label"]) for r in self.rows]
            self.word_idx = [L.LEXICON.index(w) if w in L.LEXICON else -100 for w in self.words]
            self.targets = [np.array(L.encode(w), dtype=np.int64) for w in self.words]
            self.n_resampled = 0
            short = [(r["clip_id"], w) for r, w in zip(self.rows, self.words)
                     if _active_len(r, cfg) < L.ctc_min_frames(w)]
            if short:
                raise ValueError(f"{len(short)} clipes mais curtos que U+r: {short[:5]}")

        def set_epoch(self, epoch: int) -> None:
            self._base.set_epoch(epoch)

        def __len__(self) -> int:
            return len(self.rows)

        def _raw_feats(self, i: int) -> np.ndarray:
            row = self.rows[i]
            with np.load(self._base.root / row["npz_path"]) as z:
                key = "world" if self.cfg.use_world_landmarks else "screen"
                raw, detected = z[key].astype(np.float32), z["detected"].astype(bool)
            rng = np.random.default_rng((self.cfg.seed, self._base._epoch, i))
            return process_clip(raw, detected, row["majority_hand"], self.cfg, rng=rng,
                                train=self.train, resample=False,
                                canonical_hand=self._base.canonical_hand, fps=_row_fps(row))

        def __getitem__(self, i: int):
            feats, tgt, widx, word = self._raw_feats(i), self.targets[i], self.word_idx[i], self.words[i]
            rng = np.random.default_rng((self.cfg.seed, self._base._epoch, i, 1))
            if self.train and self.cfg.aug.concat_p > 0 and rng.random() < self.cfg.aug.concat_p:
                feats, tgt, widx, word = self._compose(i, feats, rng)
            if feats.shape[0] > self.cfg.t_max:  # reamostra em vez de cortar
                feats = temporal_resample(feats, self.cfg.t_max)
                self.n_resampled += 1
            return (torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)),
                    torch.from_numpy(tgt), widx, word)

        def _compose(self, i, feats, rng):
            """junta 2-3 palavras inteiras que CABEM em t_max, com um repouso entre elas.
            na emenda a forma é interpolada e a velocidade da trajetória fica zero.
            """
            parts, tgts, words = [feats], [self.targets[i]], [self.words[i]]
            for j in rng.choice(len(self), size=int(rng.integers(1, 3)), replace=True):
                nxt = self._raw_feats(int(j))
                gap = int(rng.integers(5, 16))
                if sum(len(p) for p in parts) + gap + len(nxt) > self.cfg.t_max:
                    break
                a, b = parts[-1][-1], nxt[0]
                w = np.linspace(0, 1, gap + 2)[1:-1, None]
                bridge = (1 - w) * a + w * b
                if self.cfg.use_trajectory:
                    d = N_LANDMARKS * 3
                    bridge[:, d:d + 3] = 0.0
                parts += [bridge.astype(np.float32), nxt]
                tgts.append(self.targets[int(j)]); words.append(self.words[int(j)])
            if len(tgts) == 1:
                return feats, self.targets[i], self.word_idx[i], self.words[i]
            return np.concatenate(parts), np.concatenate(tgts), -100, "".join(words)

    def ctc_collate(batch):
        """padding + máscara (True = padding) + tamanhos REAIS.
        passar input_lengths = t_max pra todos é o erro clássico: a CTC alinha letras no padding,
        nada quebra e o modelo aprende pior.
        """
        xs, ys, widx, words = zip(*batch)
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        T = int(lengths.max())
        X = torch.zeros(len(xs), T, xs[0].shape[1])
        mask = torch.ones(len(xs), T, dtype=torch.bool)
        for b, x in enumerate(xs):
            X[b, :len(x)] = x
            mask[b, :len(x)] = False
        return {"x": X, "mask": mask, "input_lengths": lengths,
                "targets": torch.cat(ys), "target_lengths": torch.tensor([len(y) for y in ys]),
                "word_idx": torch.tensor(widx, dtype=torch.long), "words": list(words)}

except ImportError:  # pragma: no cover
    FingerspellingDataset = None  # type: ignore
    CTCFingerspellingDataset = None  # type: ignore
    collate = ctc_collate = None  # type: ignore
    LOG.info("torch not installed — Dataset/collate unavailable, NumPy stages fine")


def _row_fps(row: dict) -> float | None:
    try:
        return float(row.get("fps") or 0) or None
    except ValueError:
        return None


def _active_len(row: dict, cfg: PipelineConfig) -> int:
    """tamanho do trecho ativo já em target_fps (estimado pelo manifest)."""
    n = int(row.get("active_frames") or row.get("n_frames") or 0)
    fps = _row_fps(row)
    if cfg.target_fps and fps:
        n = int(round(n * cfg.target_fps / fps))
    return n


# ==========================================================================
# diagnósticos da CTC: rodar ANTES de treinar e anotar os números
# ==========================================================================

def report_ctc(manifest_path: str | Path, cfg: PipelineConfig | None = None) -> dict:
    """mede nos dados reais o que as correções supõem:

    - tamanhos em target_fps -> T_max sugerido (p95) e quem passa dele
    - viés da escala: CV e eta² (palavra) dentro de cada pessoa, antiga vs nova
    - erro da escala causal comparada com a do clipe
    - subida/descida da mão (o que o crop pode cortar) e clipes sem trecho parado
    """
    from scipy import stats
    import labels as L

    cfg = cfg or PipelineConfig()
    root = Path(manifest_path).parent
    rows = read_manifest(manifest_path)
    old = NormConfig(scale_mode="bone")
    causal_cfg = NormConfig(causal_window=60)
    lens, scales, pre, post, causal_err, no_hold = [], {}, [], [], [], 0
    for r in rows:
        with np.load(root / r["npz_path"]) as z:
            raw, det = z["screen"].astype(np.float32), z["detected"].astype(bool)
        raw, det = trim_to_active_segment(raw, det, pad=cfg.trim_pad)
        filled, _, _ = interpolate_gaps(raw, det, max_gap=cfg.max_gap)
        fps = _row_fps(r)
        if cfg.target_fps and fps:
            filled = temporal_resample(filled, max(2, int(round(len(filled) * cfg.target_fps / fps))))
        lens.append((r["signer"], len(filled)))
        normed, s = normalize_sequence(filled, cfg.norm, return_scale=True)
        scales.setdefault(r["signer"], []).append(
            (r["label"], float(clip_scale(filled, old)[0]), float(s[0])))
        c = clip_scale(filled, causal_cfg)
        causal_err.append(np.abs(c / s - 1.0))
        seq = append_trajectory(normed, filled, s)
        a0, a1 = letter_span(seq, cfg.aug.hold_thresh)
        if (a0, a1) == (0, len(seq)):
            no_hold += 1
        else:
            pre.append(a0 / len(seq)); post.append((len(seq) - a1) / len(seq))

    T = np.array([n for _, n in lens])
    p95 = int(np.ceil(np.percentile(T, 95)))
    print(f"\n[C2/C7] comprimento a {cfg.target_fps or 'fps original'} fps (após o corte): "
          f"min {T.min()}  p50 {int(np.median(T))}  p95 {p95}  max {T.max()}")
    print(f"        T_max sugerido = {p95}   (configurado: {cfg.t_max})")
    above: dict[str, int] = {}
    for sg, n in lens:
        if n > cfg.t_max:
            above[sg] = above.get(sg, 0) + 1
    print(f"        clipes acima de t_max={cfg.t_max} (serão reamostrados): {above or 'nenhum'}")
    if above and max(above.values()) > 0.6 * sum(above.values()):
        print("        !! concentrados num sinalizante: a reamostragem age de forma desigual"
              " entre as dobras LOSO — registre no manuscrito.")
    longest = max(L.ctc_min_frames(w) for w in L.LEXICON)
    print(f"        U+r máximo do léxico = {longest}; menor clipe = {T.min()} quadros")

    print("\n[C4] escala dentro de cada sinalizante (deveria ser ~constante):")
    print(f"     {'':10} {'CV antiga':>10} {'CV nova':>9} {'eta² antiga':>12} {'eta² nova':>10}")
    out_scale = {}
    for sg, vals in sorted(scales.items()):
        labs = np.array([v[0] for v in vals])
        res = []
        for k in (1, 2):
            v = np.array([x[k] for x in vals])
            groups = [v[labs == l] for l in sorted(set(labs)) if (labs == l).sum() > 1]
            ssb = sum(len(g) * (g.mean() - v.mean()) ** 2 for g in groups)
            eta = ssb / max(((v - v.mean()) ** 2).sum(), 1e-12)
            res.append((float(v.std() / v.mean()), float(eta),
                        float(stats.f_oneway(*groups).pvalue) if len(groups) > 1 else float("nan")))
        out_scale[sg] = res
        print(f"     {sg:10} {res[0][0]:10.3f} {res[1][0]:9.3f} {res[0][1]:12.2f} {res[1][1]:10.2f}")
    print("     eta² = fração da variação explicada pela palavra. Como os vídeos de cada"
          "\n     palavra provavelmente foram gravados juntos, parte do eta² restante pode"
          "\n     ser distância de câmera por sessão, não viés da medida.")

    e = np.concatenate(causal_err)
    print(f"\n[C5] escala causal (60 quadros) vs do clipe: |erro| p50 {np.median(e):.3f}"
          f"  p95 {np.percentile(e, 95):.3f}   (augmentation de escala cobre ±"
          f"{cfg.aug.scale_range[1] - 1:.0%})")

    print(f"\n[C1] subida da mão: mediana {np.median(pre):.0%} do clipe (p90 {np.percentile(pre, 90):.0%});"
          f" descida: {np.median(post):.0%} (p90 {np.percentile(post, 90):.0%})")
    print(f"     sem trecho parado (crop desligado nesses): {no_hold} de {len(rows)}")
    print(f"     o crop antigo tirava até {1 - cfg.aug.crop_min_ratio:.0%} de UMA ponta")
    return {"t_max_p95": p95, "above_t_max": above, "scale": out_scale,
            "causal_err_p95": float(np.percentile(e, 95)), "prep_median": float(np.median(pre)),
            "retr_median": float(np.median(post)), "no_hold": no_hold}


# ==========================================================================
# autoteste
# ==========================================================================

def _synthetic_clip(T: int = 97, rng=None) -> tuple[np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng(0)
    base = rng.normal(0, 0.05, size=(N_LANDMARKS, 3)).astype(np.float32)
    base[WRIST] = 0.0
    base[INDEX_MCP] = [0.10, -0.10, 0.0]
    base[PINKY_MCP] = [-0.10, -0.10, 0.0]
    t = np.linspace(0, 2 * np.pi, T, dtype=np.float32)[:, None, None]
    seq = base[None] + 0.02 * np.sin(t)
    seq = seq * 0.7 + np.array([0.4, 0.5, 0.0], dtype=np.float32)  # posição da câmera
    detected = np.ones(T, dtype=bool)
    detected[30:37] = False  # buraco curto -> interpolado, confiável
    detected[70:88] = False  # buraco longo -> interpolado, marcado
    seq[~detected] = np.nan
    return seq.astype(np.float32), detected


def selftest() -> None:
    rng = np.random.default_rng(0)
    seq, detected = _synthetic_clip(rng=rng)

    filled, reliable, interp = interpolate_gaps(seq, detected, max_gap=8)
    assert np.isfinite(filled).all(), "interpolation left NaNs"
    assert filled.shape == seq.shape, "interpolation changed the timeline"
    assert reliable[30:37].all(), "short gap should be marked reliable"
    assert not reliable[70:88].any(), "long gap should be flagged unreliable"
    assert interp.sum() == (~detected).sum()

    normed = normalize_sequence(filled, NormConfig())
    assert np.allclose(normed[:, WRIST, :], 0, atol=1e-5), "wrist not at origin"

    # invariância a translação e escala (o objetivo da normalização)
    moved = filled * 2.5 + np.array([0.3, -0.2, 0.1], dtype=np.float32)
    assert np.allclose(normed, normalize_sequence(moved, NormConfig()), atol=1e-4), \
        "normalization is not similarity-invariant"

    for tgt in (32, 64, 97, 150):
        r = temporal_resample(normed, tgt)
        assert r.shape == (tgt, N_LANDMARKS, 3), f"resample gave {r.shape}"
        assert np.allclose(r[0], normed[0], atol=1e-5)
        assert np.allclose(r[-1], normed[-1], atol=1e-5), "endpoints not preserved"

    rolled = _canonicalize_roll(normed, 1e-6)
    v = rolled[:, MIDDLE_MCP, :2]
    assert np.allclose(v[:, 0], 0, atol=1e-4), "roll canonicalization: x not zeroed"
    assert (v[:, 1] <= 1e-4).all(), "roll canonicalization: not aligned to -y"
    assert np.allclose(
        np.linalg.norm(rolled, axis=-1), np.linalg.norm(normed, axis=-1), atol=1e-4
    ), "roll canonicalization is not a rigid motion"

    mirrored = canonicalize_handedness(normed, "Left", "Right")
    assert np.allclose(mirrored[..., 0], -normed[..., 0])
    assert np.allclose(canonicalize_handedness(normed, "Right", "Right"), normed)

    cfg = PipelineConfig(target_frames=64)
    a = process_clip(seq, detected, "Right", cfg, rng=np.random.default_rng(1), train=True)
    b = process_clip(seq, detected, "Right", cfg, train=False)
    assert a.shape == b.shape == (64, 66) == (64, cfg.feature_dim)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert not np.allclose(a, b), "augmentation had no effect"

    cfg2 = PipelineConfig(target_frames=64, use_velocity=True, use_bones=True)
    c = process_clip(seq, detected, "Right", cfg2, train=False)
    assert c.shape == (64, cfg2.feature_dim) == (64, 63 + 3 + 63 + 60)
    cfg63 = PipelineConfig(target_frames=64, use_trajectory=False)
    assert process_clip(seq, detected, "Right", cfg63, train=False).shape == (64, 63)

    # o caminho pad + máscara tem que manter o tamanho real (sem corte)
    cfg_notrim = PipelineConfig(target_frames=64, trim_to_active=False)
    d = process_clip(seq, detected, "Right", cfg_notrim, train=False, resample=False)
    assert d.shape == (seq.shape[0], 66), f"resample=False changed length: {d.shape}"
    # 60 -> 30 fps corta o tamanho pela metade
    d30 = process_clip(seq, detected, "Right", cfg_notrim, train=False, resample=False, fps=60.0)
    assert d30.shape[0] == round(seq.shape[0] / 2), d30.shape

    # a escala do triângulo não muda com a rotação da palma; o osso 2D antigo muda
    yaw = math.radians(70)
    Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0],
                   [-math.sin(yaw), 0, math.cos(yaw)]], dtype=np.float32)
    hand = filled[:5] - filled[:5, WRIST:WRIST + 1]
    turned = hand @ Ry.T
    tri = lambda s: clip_scale(s, NormConfig(min_frontal=0.0))[0]
    bone2d = lambda s: np.median(np.linalg.norm(s[:, INDEX_MCP, :2] - s[:, PINKY_MCP, :2], axis=-1))
    assert abs(tri(turned) / tri(hand) - 1) < 1e-4, "triangle scale changed under rotation"
    assert bone2d(turned) / bone2d(hand) < 0.6, "x/y bone length shrinks with the palm sideways"

    # a trajetória sobrevive à centralização; o crop seguro não corta letras
    walk = filled.copy()
    walk += np.linspace(0, 1, len(walk))[:, None, None].astype(np.float32) * [0.3, 0, 0]
    nw, sw = normalize_sequence(walk, NormConfig(), return_scale=True)
    tw = append_trajectory(nw, walk, sw)
    assert tw.shape == (len(walk), 22, 3) and np.allclose(tw[:, WRIST], 0, atol=1e-6)
    fw = build_features(tw)
    assert fw.shape[1] == 66 and fw[1:, 63] .mean() > 0, "wrist velocity lost"
    span = (20, len(tw) - 15)
    for k in range(300):
        cr = safe_temporal_crop(tw, np.random.default_rng(k), 0.8, span)
        assert len(cr) >= span[1] - span[0], "safe crop cut into the letters"
        start = int(np.flatnonzero(np.all(np.isclose(tw[:, TRAJ], cr[0, TRAJ]), axis=1))[0])
        assert start <= span[0] and start + len(cr) >= span[1]

    # o dataset de classificação reamostra em vez de truncar
    long = np.repeat(seq, 3, axis=0)
    f_long = process_clip(long, np.repeat(detected, 3), "Right", cfg_notrim, train=False,
                          resample=False)
    r_long = temporal_resample(f_long, 64)
    assert np.allclose(r_long[-1], f_long[-1]), "resample must keep the last frame"

    # corte: os frames mortos das pontas saem, o meio fica igual
    dead = detected.copy()
    dead[:25] = False  # a pessoa ainda não levantou a mão
    dead[-20:] = False  # a mão já abaixou
    padded = seq.copy()
    padded[~dead] = np.nan
    first, last = int(np.flatnonzero(dead)[0]), int(np.flatnonzero(dead)[-1])

    g = gap_profile(dead)
    assert g["lead"] == first, f"gap_profile lead wrong: {g}"
    assert g["trail"] == len(dead) - 1 - last, f"gap_profile trail wrong: {g}"
    assert g["active"] == last - first + 1
    assert g["interior_total"] == int((~dead[first:last + 1]).sum())
    assert g["lead"] + g["trail"] + g["interior_total"] == int((~dead).sum()), \
        "gap_profile does not account for every missing frame"

    tr_seq, tr_det = trim_to_active_segment(padded, dead, pad=2)
    assert len(tr_seq) == (last + 1 + 2) - (first - 2), f"trim length wrong: {len(tr_seq)}"
    assert tr_det[2] and tr_det[-3], "trim cut into the active segment"
    assert int(tr_det.sum()) == int(dead.sum()), "trimming lost real detections"
    assert gap_profile(tr_det)["interior_total"] == g["interior_total"], \
        "trimming changed the interior gap structure"

    e = process_clip(padded, dead, "Right", cfg, train=False)
    assert e.shape == (64, 66) and np.isfinite(e).all()
    assert len(timeline_str(dead, width=68)) == 68

    rows = [
        {"signer": f"s{s}", "label": chr(65 + l), "i": s * 26 + l}
        for s in range(4) for l in range(26)
    ]
    folds = list(loso_folds(rows))
    assert len(folds) == 4
    for held, tr, te in folds:
        assert not (set(tr) & set(te)), "LOSO folds overlap"
        assert len(tr) + len(te) == len(rows)
        assert {rows[i]["signer"] for i in te} == {held}
        assert held not in {rows[i]["signer"] for i in tr}, "signer leaked into train"

    tr, te = stratified_signer_dependent_split(rows, np.random.default_rng(0))
    assert not (set(tr) & set(te)) and len(tr) + len(te) == len(rows)

    print("selftest OK — all invariants hold")


# ==========================================================================
# linha de comando
# ==========================================================================

QUICKSTART = """\
Run order (each step gates the next):

  0) check the NumPy logic, no videos needed
     python preprocessing.py selftest

  1) check how paths map to (signer, label) -- DO NOT SKIP
     python preprocessing.py extract \\
       --videos-root data/videos_surdos_palavras \\
       --out-dir data/vidios_surdos_palavras_processed \\
       --dry-run

  2) eyeball the tracking on one clip per signer
     python preprocessing.py overlay \\
       --video data/videos_surdos_palavras/1/pessoa1video1-01.mp4 \\
       --out check_pessoa1.mp4 \\
       --model-path mediapipe/hand_landmarker.task

  3) smoke test on 20 clips
     python preprocessing.py extract \\
       --videos-root data/videos_surdos_palavras \\
       --out-dir data/vidios_surdos_palavras_processed \\
       --model-path mediapipe/hand_landmarker.task --limit 20

  4) full run: same as (3) without --limit   [~20-60 min]

  5) diagnostics to record for the paper
     python preprocessing.py report \\
       --manifest data/vidios_surdos_palavras_processed/manifest.csv

Model file: hand_landmarker.task (NOT holistic_landmarker.task -- the Tasks
Python API has no HolisticLandmarker). Download once:
  curl -L -o mediapipe/hand_landmarker.task https://storage.googleapis.com\
/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
"""


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=QUICKSTART,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # não é obrigatório: rodar sem argumentos (botão Run da IDE) roda o selftest em vez de dar erro
    sub = p.add_subparsers(dest="cmd")

    ex = sub.add_parser("extract", help="videos -> landmark cache + manifest")
    ex.add_argument("--videos-root", required=True)
    ex.add_argument("--out-dir", required=True)
    ex.add_argument("--model-path", default="hand_landmarker.task")
    ex.add_argument("--pattern", default="**/*.mp4")
    ex.add_argument("--num-hands", type=int, default=1)
    ex.add_argument("--min-detection-conf", type=float, default=0.5)
    ex.add_argument("--signer-regex", default=r"pessoa\d+",
                    help="regex matched against the FILENAME to get the signer id")
    ex.add_argument("--label-from", default="parent",
                    choices=["parent", "grandparent", "stem"],
                    help="where the class label comes from")
    ex.add_argument("--limit", type=int, default=None,
                    help="extract only the first N videos (smoke test)")
    ex.add_argument("--dry-run", action="store_true",
                    help="only show how paths parse into (signer, label); extract nothing")

    ov = sub.add_parser("overlay", help="annotated video to eyeball the tracking")
    ov.add_argument("--video", required=True)
    ov.add_argument("--out", default="overlay.mp4")
    ov.add_argument("--model-path", default="hand_landmarker.task")
    ov.add_argument("--num-hands", type=int, default=1)
    ov.add_argument("--min-detection-conf", type=float, default=0.5)

    rp = sub.add_parser("report", help="handedness / dropout diagnostics")
    rp.add_argument("--manifest", required=True)

    rc = sub.add_parser("report-ctc", help="T_max, viés de escala, subida/descida (antes de treinar)")
    rc.add_argument("--manifest", required=True)

    sub.add_parser("selftest", help="run NumPy-stage invariant checks")

    args = p.parse_args(argv)

    if args.cmd is None:
        print(QUICKSTART)
        print("=" * 72)
        print("No subcommand given — running `selftest` (the only one that needs")
        print("no arguments and no video files).\n")
        selftest()
        return 0

    if args.cmd == "extract":
        parse = path_parser(args.signer_regex, args.label_from)
        if args.dry_run:
            preview_parse(args.videos_root, parse, pattern=args.pattern)
            return 0
        cfg = ExtractConfig(
            model_path=args.model_path,
            num_hands=args.num_hands,
            min_hand_detection_confidence=args.min_detection_conf,
        )
        extract_dataset(args.videos_root, args.out_dir, cfg,
                        pattern=args.pattern, parse=parse, limit=args.limit)
        report_extraction(Path(args.out_dir) / "manifest.csv")
    elif args.cmd == "overlay":
        cfg = ExtractConfig(
            model_path=args.model_path,
            num_hands=args.num_hands,
            min_hand_detection_confidence=args.min_detection_conf,
        )
        overlay_clip(args.video, args.out, cfg)
    elif args.cmd == "report":
        report_extraction(args.manifest)
    elif args.cmd == "report-ctc":
        report_ctc(args.manifest)
    else:
        selftest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())