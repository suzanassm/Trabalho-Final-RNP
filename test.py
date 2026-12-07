"""roda o pipeline passo a passo pelo PyCharm, sem argumentos.

deixe na mesma pasta do preprocessing.py, mude o PASSO aqui embaixo e aperte Run.
o script acha as pastas sozinho, não precisa configurar nada no PyCharm.
"""

# mude só esta linha

PASSO = 6

# 1 = confere como os nomes dos arquivos viram (pessoa, palavra). não escreve nada
# 2 = gera um vídeo com o esqueleto da mão desenhado
# 3 = extrai só 20 clipes (teste, ~1 min)
# 4 = extrai os 1040 clipes (20 a 60 min)
# 5 = diagnósticos do dataset extraído
# 6 = diagnósticos da CTC (T_max, escala, subida/descida da mão). rodar antes de treinar
# 7 = treino LOSO completo (horas na CPU)
# 8 = treino rápido: 1 dobra, 3 épocas (só pra ver se roda)

# caminhos (mudar só se as pastas tiverem outro nome)

PASTA_VIDEOS = "data/videos_surdos_palavras"
PASTA_SAIDA = "data/vidios_surdos_palavras_processed"
ARQUIVO_MODELO = "mediapipe/hand_landmarker.task"

# vídeo usado só no PASSO 2
VIDEO_PARA_OLHAR = "data/videos_surdos_palavras/1/pessoa3video1-01.mp4"

# como ler o nome do arquivo. ex: data/videos_surdos_palavras/1/pessoa1video1-01.mp4
#   palavra = nome da pasta ("1")
#   pessoa  = o "pessoa1" do nome do arquivo
REGEX_SINALIZADOR = r"pessoa\d+"
PALAVRA_VEM_DE = "parent"  # "parent" = nome da pasta do vídeo

# daqui pra baixo não precisa mexer

import sys
from pathlib import Path

import preprocessing as P


def achar_raiz_do_projeto() -> Path:
    """sobe a partir deste arquivo até achar a pasta dos vídeos.
    assim não precisa acertar o Working directory do PyCharm (causa do FileNotFoundError mais comum).
    """
    candidatas = [Path.cwd()] + list(Path(__file__).resolve().parents)
    for base in candidatas:
        if (base / PASTA_VIDEOS).is_dir():
            return base
    print("=" * 72)
    print("NAO ACHEI A PASTA DOS VIDEOS")
    print("=" * 72)
    print(f"\nProcurei por '{PASTA_VIDEOS}' a partir de:")
    for base in candidatas[:6]:
        print(f"   {base}")
    print("\nO que fazer:")
    print("  - confira se o nome da pasta esta certo na variavel PASTA_VIDEOS")
    print("  - ou mova este arquivo para dentro da pasta do projeto")
    sys.exit(1)


def checar_modelo(raiz: Path) -> Path:
    modelo = raiz / ARQUIVO_MODELO
    if not modelo.is_file():
        print("=" * 72)
        print("NAO ACHEI O ARQUIVO DO MODELO")
        print("=" * 72)
        print(f"\nEsperava encontrar: {modelo}")
        print("\nBaixe uma vez com este comando no terminal:")
        print("  curl -L -o mediapipe/hand_landmarker.task \\")
        print("    https://storage.googleapis.com/mediapipe-models/hand_landmarker"
              "/hand_landmarker/float16/1/hand_landmarker.task")
        sys.exit(1)
    return modelo


def main() -> None:
    raiz = achar_raiz_do_projeto()
    print(f"pasta do projeto: {raiz}")
    print(f"executando o PASSO {PASSO}\n")

    parse = P.path_parser(REGEX_SINALIZADOR, PALAVRA_VEM_DE)

    # ---------------------------------------------------------------- PASSO 1
    if PASSO == 1:
        print("PASSO 1 — conferindo como os arquivos viram (sinalizador, palavra)")
        print("Nada e escrito no disco.\n")
        r = P.preview_parse(raiz / PASTA_VIDEOS, parse)
        print()
        if r["ok_to_extract"] and r["balanced"]:
            print(">>> DEU CERTO. Agora mude para PASSO = 2 e rode de novo.")
        elif r["ok_to_extract"]:
            print(">>> O PARSE ESTA CORRETO.")
            print(f"    Faltam {r['missing']} arquivos no disco (linhas com '~' acima),")
            print("    o que nao e um erro de leitura dos nomes. Pode seguir:")
            print("    mude para PASSO = 2 e rode de novo.")
        else:
            print(">>> DEU PROBLEMA DE VERDADE. Leia os avisos com '!!' acima.")
            print("    A correcao e ajustar REGEX_SINALIZADOR ou PALAVRA_VEM_DE")
            print("    la em cima neste arquivo.")

    # ---------------------------------------------------------------- PASSO 2
    elif PASSO == 2:
        modelo = checar_modelo(raiz)
        video = raiz / VIDEO_PARA_OLHAR
        if not video.is_file():
            print(f"nao achei o video: {video}")
            print("ajuste VIDEO_PARA_OLHAR la em cima.")
            sys.exit(1)
        saida = raiz / "check_overlay.mp4"
        print("PASSO 2 — desenhando os landmarks sobre o video\n")
        P.overlay_clip(video, saida, P.ExtractConfig(model_path=str(modelo)))
        print(f"\n>>> ABRA ESTE ARQUIVO E ASSISTA: {saida}")
        print("    Confira: o esqueleto acompanha a mao que sinaliza?")
        print("    Repita trocando VIDEO_PARA_OLHAR para um video de cada pessoa.")
        print("    Se estiver bom, mude para PASSO = 3.")

    # ------------------------------------------------------------- PASSO 3 e 4
    elif PASSO in (3, 4):
        modelo = checar_modelo(raiz)
        limite = 20 if PASSO == 3 else None
        print(f"PASSO {PASSO} — extraindo "
              f"{'20 clipes (teste)' if limite else 'o dataset inteiro'}")
        print("Pode demorar. O progresso aparece a cada 25 clipes.\n")
        manifest = P.extract_dataset(
            raiz / PASTA_VIDEOS,
            raiz / PASTA_SAIDA,
            P.ExtractConfig(model_path=str(modelo)),
            parse=parse,
            limit=limite,
        )
        print()
        P.report_extraction(manifest)
        print(f"\n>>> PRONTO. Cache em: {raiz / PASTA_SAIDA}")
        print("    Mude para PASSO = 4 (completo)." if PASSO == 3
              else "    Extracao completa concluida.")

    # ---------------------------------------------------------------- PASSO 5
    elif PASSO == 5:
        manifest = raiz / PASTA_SAIDA / "manifest.csv"
        if not manifest.is_file():
            print(f"nao achei {manifest} — rode o PASSO 3 ou 4 antes.")
            sys.exit(1)
        print("PASSO 5 — diagnosticos do dataset\n")
        P.report_extraction(manifest)

    # ---------------------------------------------------------------- PASSO 6
    elif PASSO == 6:
        manifest = raiz / PASTA_SAIDA / "manifest.csv"
        if not manifest.is_file():
            print(f"nao achei {manifest} — rode o PASSO 4 antes.")
            sys.exit(1)
        print("PASSO 6 — diagnosticos do caminho CTC\n")
        r = P.report_ctc(manifest)
        print(f"\n>>> Anote estes numeros. T_max sugerido = {r['t_max_p95']}.")

    # ------------------------------------------------------------- PASSO 7 e 8
    elif PASSO in (7, 8):
        import train as T
        manifest = str(raiz / PASTA_SAIDA / "manifest.csv")
        rapido = PASSO == 8
        print(f"PASSO {PASSO} — treino LOSO {'(teste rapido)' if rapido else '(completo)'}\n")
        T.run_loso(P.PipelineConfig(), T.TrainConfig(epochs=3 if rapido else 200),
                   out=str(raiz / "runs" / ("teste_rapido" if rapido else "etapa1")),
                   manifest=manifest, folds=1 if rapido else None)

    else:
        print(f"PASSO = {PASSO} nao existe. Use de 1 a 8.")
        sys.exit(1)


if __name__ == "__main__":
    main()