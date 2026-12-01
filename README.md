# Classificação de Tumores Cerebrais em Imagens de Ressonância Magnética

Projeto Final da disciplina **Processamento de Imagens**.

## Equipe

- Eleonora de Mello Gaspari (matrícula A2600919)

## Links

| Item | Link |
|---|---|
| Repositório (código, sem o dataset) | https://github.com/nora-gaspari/classificacao-tumor-cerebral-mri |
| Vídeo de apresentação | https://drive.google.com/file/d/13PlJznEpzSkp714UbP15CObzTvhszTE3/view?usp=drive_link |
| Dataset | [Brain Tumor MRI Dataset - Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |

## Descrição

O objetivo é classificar imagens de ressonância magnética (MRI) do cérebro em **4 classes**:

- `glioma`
- `meningioma`
- `pituitary` (tumor de hipófise)
- `notumor` (sem tumor)

O dataset tem 7.200 imagens em tons de cinza, de tamanhos variados e balanceadas entre as classes:

- **Treino:** 5.600 imagens (1.400 por classe).
- **Teste:** 1.600 imagens (400 por classe).

O projeto implementa **as duas abordagens** pedidas no enunciado, em dois notebooks independentes.

### Abordagem 1 - Clássica: extração de características + classificadores (`01_abordagem_classica.ipynb`)

**Pré-processamento:**

1. Recorte automático da região do cérebro, com limiarização de Otsu, abertura morfológica e maior contorno.
2. Redimensionamento para 128x128.
3. Equalização adaptativa de histograma (CLAHE).

**Extração de características.** Em aula foram vistos os extratores histograma, LBP, SIFT e HOG. Este projeto usa extratores **diferentes**, combinados num vetor de 56 atributos:

| Extrator | Descrição | Atributos |
|---|---|---|
| **Banco de filtros de Gabor** | 12 filtros (4 orientações x 3 comprimentos de onda). Média e desvio padrão da resposta de cada filtro. | 24 |
| **GLCM (descritores de Haralick)** | Matriz de co-ocorrência com 32 níveis, distâncias 1 e 3, média em 4 ângulos. Contraste, dissimilaridade, homogeneidade, energia, correlação e ASM. | 12 |
| **Transformada Wavelet Discreta 2D** | Wavelet Daubechies `db2` com 3 níveis. Energia média e desvio padrão de cada sub-banda de detalhe (H, V, D) e da aproximação. | 20 |

**Classificadores**, com hiperparâmetros escolhidos por `GridSearchCV` (validação cruzada estratificada de 5 folds só no treino):

- **SVM** com kernel RBF.
- **Random Forest**.
- **HistGradientBoosting** (não visto em aula).

O notebook também traz uma análise de ablação (cada extrator isolado) e a importância dos atributos.

### Abordagem 2 - CNN pré-treinada com fine-tuning (`02_cnn_efficientnet.ipynb`)

- **Modelo base:** **EfficientNetB0** pré-treinada na ImageNet (Keras / TensorFlow).
- **Camadas removidas:** o topo de classificação original da ImageNet (`include_top=False`).
- **Camadas adicionadas:** data augmentation (flip horizontal, rotação, zoom e contraste), `GlobalAveragePooling2D`, `BatchNormalization`, `Dropout(0.4)`, `Dense(128, ReLU, L2)`, `Dropout(0.3)` e `Dense(4, softmax)`.
- **Fase 1:** base congelada, treino só das novas camadas com Adam e taxa de aprendizado `1e-3`.
- **Fase 2 (fine-tuning):** descongela as últimas 60 camadas da base, com Adam e taxa de aprendizado `1e-4`. As camadas BatchNormalization continuam congeladas.
- **Outros hiperparâmetros:** até 15 + 15 épocas, batch 32, label smoothing 0.1, `EarlyStopping`, `ReduceLROnPlateau` e 20% do treino separado para validação.

## Resultados (conjunto de teste, 1.600 imagens)

Precisão, recall e F1-score com média macro.

| Modelo | Acurácia | Precisão | Recall | F1-score |
|---|---|---|---|---|
| **EfficientNetB0** + fine-tuning | **95,12%** | 0,9540 | 0,9513 | 0,9502 |
| Gabor + GLCM + Wavelet + **SVM (RBF)** | **89,38%** | 0,9003 | 0,8938 | 0,8906 |
| Gabor + GLCM + Wavelet + **HistGradientBoosting** | **88,19%** | 0,8879 | 0,8819 | 0,8775 |
| Gabor + GLCM + Wavelet + **Random Forest** | **83,44%** | 0,8378 | 0,8344 | 0,8285 |

As matrizes de confusão, os relatórios por classe e as curvas de treinamento estão nos notebooks e na pasta `resultados/`.

Ablação da abordagem clássica (SVM, teste):

| Atributos | Nº | Acurácia |
|---|---|---|
| Gabor | 24 | 83,94% |
| GLCM | 12 | 70,88% |
| Wavelet | 20 | 80,88% |
| Gabor + GLCM | 36 | 88,06% |
| Fusão (todos) | 56 | 89,38% |

A fusão dos três extratores supera cada um isoladamente. O Gabor é o extrator individual mais forte.

## Bibliotecas utilizadas

- Python 3
- TensorFlow / Keras
- scikit-learn
- scikit-image
- OpenCV
- PyWavelets
- NumPy, SciPy, Pandas
- Matplotlib
- kagglehub

## Instruções de uso

### Google Colab

1. Abra o notebook no Colab: `Arquivo > Fazer upload de notebook`, ou abra direto do GitHub.
2. Para a CNN, ative a GPU: `Ambiente de execução > Alterar o tipo de ambiente de execução > GPU`.
3. Execute todas as células: `Ambiente de execução > Executar tudo`.

O dataset é baixado automaticamente do Kaggle pelo `kagglehub`. Não é preciso fazer upload manual.

### Local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Execute `01_abordagem_classica.ipynb` e depois `02_cnn_efficientnet.ipynb`. O segundo notebook compara os resultados das duas abordagens.

Para usar uma cópia local do dataset, defina a variável de ambiente `DATASET_DIR` com a pasta que contém `Training/` e `Testing/`.

## Estrutura

```
.
├── 01_abordagem_classica.ipynb   # pré-processamento + Gabor + GLCM + Wavelet + SVM / RF / HGB
├── 02_cnn_efficientnet.ipynb     # EfficientNetB0 com fine-tuning
├── resultados/                   # métricas (.csv) e figuras geradas
├── requirements.txt
└── README.md
```
