# Reconhecimento da datilologia em Libras com Transformers

Projeto final de Suzana Miranda (matrícula 231037020).

A datilologia é a soletração de palavras letra por letra com o alfabeto manual. Em Libras ela é usada para nomes próprios, siglas e palavras que não têm sinal. A pergunta do projeto é se um Transformer treinado só com os pontos da mão consegue transcrever palavras soletradas a partir de vídeo, com um erro de caracteres aceitável, mesmo com poucos dados.

A ideia geral:

```
vídeo -> MediaPipe (21 pontos da mão por frame) -> normalização -> Transformer -> CTC -> palavra
```

O modelo não escolhe entre palavras prontas. Ele diz qual letra está aparecendo em cada momento do vídeo, e a CTC transforma essa sequência em texto. Por isso ele pode escrever palavras que nunca viu no treino.

## Dados

- 4 pessoas (pessoa1 a pessoa4), 26 palavras, 10 repetições de cada: 1.037 clipes (faltam 3 dos 1.040).
- Vídeos a 60 fps, reduzidos para 30 fps no pré-processamento.
- Cada pasta `1` a `26` é uma palavra, e a palavra N começa com a N-ésima letra do alfabeto. Assim todas as letras aparecem pelo menos uma vez como inicial:

| | | | | | |
|---|---|---|---|---|---|
| 1 AMANDA | 2 BEATRIZ | 3 CAMILA | 4 DUBLIN | 5 EDUARDO | 6 FERNANDO |
| 7 GABRIELA | 8 HELSINQUE | 9 ITÁLIA | 10 JACARTA | 11 KYOTO | 12 LUXEMBURGO |
| 13 MARIANA | 14 NAIROBI | 15 OSLO | 16 PORTUGAL | 17 QATAR | 18 RAPHAEL |
| 19 SAMUEL | 20 TOKYO | 21 URUGUAI | 22 VANCOUVER | 23 WILLIAM | 24 XANGAI |
| 25 YURI | 26 ZIMBABWE | | | | |

O mapeamento fica em `labels.py`. Acentos são removidos (ITÁLIA vira ITALIA), porque o alfabeto manual não tem letra acentuada.

Estrutura esperada das pastas:

```
data/videos_surdos_palavras/<palavra>/pessoaXvideoY-NN.mp4      vídeos originais
data/vidios_surdos_palavras_processed/manifest.csv               um clipe por linha
data/vidios_surdos_palavras_processed/landmarks/*.npz            pontos extraídos
mediapipe/hand_landmarker.task                                   modelo do MediaPipe
```

## Pipeline

**1. Extração** (`preprocessing.py`, roda uma vez só). O MediaPipe HandLandmarker acha os 21 pontos da mão em cada frame. Frame sem mão fica como NaN (não zero, porque zero é uma posição válida). Tudo vai para um `.npz` por clipe e para o `manifest.csv`, com pessoa, palavra e estatísticas de detecção.

**2. Normalização** (no treino):
- corta os frames do começo e do fim em que a mão ainda não apareceu;
- interpola os frames em que o MediaPipe perdeu a mão no meio do sinal;
- centraliza no pulso e divide pela escala da mão (o triângulo pulso, base do indicador e base do mínimo, medido nos quadros com a palma de frente). Isso tira a diferença de posição e de distância da câmera entre as pessoas;
- guarda a velocidade do pulso antes de centralizar. Sem isso as letras com movimento (H, J, K, X, Y, Z) ficavam iguais às paradas.

Cada frame vira 66 números: 63 da forma da mão (21 pontos x 3) e 3 da velocidade do pulso.

**3. Augmentation** (só no treino): rotação pequena, ruído nos pontos, mudança de velocidade, frames apagados e repouso no começo. O corte aleatório no tempo só tira a subida e a descida da mão, para nunca cortar uma letra e manter o rótulo inteiro.

**4. Modelo** (`model_ctc.py`): projeção linear para 128 dimensões, média de 2 em 2 quadros, 4 camadas de encoder Transformer (4 heads) e uma saída de 27 classes por quadro (26 letras + blank), treinada com CTC. Tem também uma cabeça auxiliar que tenta adivinhar a palavra inteira; ela só ajuda no começo do treino. São cerca de 820 mil parâmetros.

## Avaliação

O treino usa LOSO (*leave-one-signer-out*): em cada dobra uma pessoa fica de fora e só é usada no teste final. Outra pessoa, tirada das três de treino, serve de validação para escolher o melhor checkpoint. Assim o modelo é sempre testado em alguém que ele nunca viu.

Métricas (`decoding.py`):

- **CER** (taxa de erro de caracteres), lendo letra a letra. É a métrica principal.
- **Acurácia de palavra** com a mesma leitura letra a letra.
- **Acurácia no léxico de 26**: escolhe a palavra mais provável entre as 26. Fica inflada, porque cada palavra tem uma inicial diferente e acertar a primeira letra já basta.
- **Acurácia no léxico com distratores** (~130 palavras com as mesmas iniciais, como MARINA e MARIANA): mostra se o modelo lê além da primeira letra.
- Acerto por posição da letra (início, meio e fim), KYOTO x TOKYO (mesmas letras, ordem diferente) e WILLIAM (letra repetida).

## Resultados até agora

Por enquanto só rodei uma dobra (teste na pessoa1, validação na pessoa2), com 150 épocas na CPU (~11 minutos). Os arquivos estão em `runs/saida_suja/`.

| Métrica | Resultado |
|---|---|
| CER no teste | 16,0% |
| Acurácia de palavra (letra a letra) | 31,7% |
| Acurácia no léxico de 26 | 99,2% |
| Acurácia no léxico com distratores | 96,5% |
| Acerto da 1ª letra / do meio / da última | 95,8% / 85,2% / 79,9% |
| KYOTO x TOKYO | 40% |
| CER de WILLIAM | 18,6% |

O modelo erra mais no fim da palavra do que no começo. O léxico com distratores continua alto, então ele não está só olhando a inicial. Falta rodar as 4 dobras para ter média e desvio.

## Como rodar

```bash
pip install -r requirements.txt
```

Se não tiver o modelo do MediaPipe:

```bash
curl -L -o mediapipe/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

O jeito mais fácil é pelo PyCharm, com o `test.py`: muda o número do `PASSO` no topo e aperta Run.

| PASSO | O que faz |
|---|---|
| 1 | confere como os nomes dos arquivos viram (pessoa, palavra) |
| 2 | gera `check_overlay.mp4` com o esqueleto da mão desenhado |
| 3 | extrai só 20 clipes (teste rápido) |
| 4 | extrai tudo (20 a 60 min) |
| 5 | diagnósticos da extração |
| 6 | diagnósticos da CTC (rodar antes de treinar) |
| 7 | treino LOSO completo, 4 dobras (horas na CPU) |
| 8 | treino rápido: 1 dobra, 3 épocas |

Pelo terminal:

```bash
python preprocessing.py selftest                    # testa a normalização sem vídeo
python preprocessing.py report-ctc --manifest data/vidios_surdos_palavras_processed/manifest.csv
python train.py                                     # 4 dobras -> runs/etapa1/
python train.py --epochs 3 --folds 1                # só para ver se roda
```

Para ver o que o modelo está fazendo por dentro:

```bash
python run_dirty.py 150                             # 1 dobra, guarda a saída bruta
python plot_evolution.py WILLIAM                    # como a saída muda durante o treino
python inspect_raw_output.py --model runs/saida_suja/model_pessoa1.pt --word YURI
```

Depois de reextrair os pontos, rodar `python add_word_labels.py` para recolocar as colunas de palavra no manifest.

## Arquivos

| Arquivo | Para que serve |
|---|---|
| `preprocessing.py` | extração com MediaPipe, normalização, augmentation, datasets e dobras LOSO |
| `labels.py` | pasta -> palavra -> letras, alfabeto da CTC |
| `model_ctc.py` | o Transformer com saída CTC |
| `train.py` | treino LOSO |
| `decoding.py` | decodificação (letra a letra, por léxico e em tempo real) e métricas |
| `test.py` | roda tudo passo a passo pelo PyCharm |
| `compare.py` | figuras de antes e depois da normalização |
| `run_dirty.py`, `plot_evolution.py`, `inspect_raw_output.py` | olhar a saída bruta do modelo |
| `add_word_labels.py` | acrescenta as colunas de palavra no manifest |
| `main.py`, `transformer.py` | primeiras versões: extração com o Holistic e um Transformer de tradução de texto, que estudei antes. Não fazem parte do pipeline atual |

## Limitações e próximos passos

- Só 4 pessoas, então o resultado de cada dobra varia bastante.
- Cada palavra foi gravada numa sessão, e a escala da mão ainda muda um pouco de palavra para palavra. Pode ser distância da câmera em cada gravação.
- 37 clipes passam de 160 quadros e são reamostrados; 30 deles são da pessoa4, que sinaliza mais devagar.
- Próximos passos: rodar as 4 dobras, comparar com uma BiLSTM e testar a versão com RoPE para tempo real (`--pos-encoding rope`).

