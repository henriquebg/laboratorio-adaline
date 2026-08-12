# Laboratório Adaline

O projeto é dividido em três etapas independentes:

```text
laboratorio-adaline/
├── 01_editor_entradas/
│   ├── editor.html
│   ├── editor.css
│   └── editor.js
├── 02_treinamento/
│   ├── train.py
│   └── treinar.bat
└── 03_resultados_inferencia/
    ├── resultados.html
    ├── resultados.css
    └── resultados.js
```

## Execução no Windows

1. Abra `01_editor_entradas/editor.html` no navegador.
2. Crie as entradas e exporte o arquivo `dataset.json`.
3. Mova `dataset.json` para a pasta `02_treinamento`, ao lado de `train.py`.
4. Execute `02_treinamento/treinar.bat`.
5. Abra `03_resultados_inferencia/resultados.html` no navegador.
6. Carregue o arquivo `02_treinamento/resultados.json`.

Não é necessário instalar bibliotecas com `pip`. É necessário ter o Python 3 instalado.

O treinamento gera dois arquivos na própria pasta `02_treinamento`:

- `resultados.json`: métricas, histórico das épocas e resultados das entradas;
- `modelo.pkl`: pesos, limiar e metadados do modelo final, sem o histórico.

Nos arquivos JSON, cada vetor de pixels e de pesos é mantido em uma única linha.

## Execução pelo terminal

Entre na pasta `02_treinamento` e execute:

```bash
python train.py
```

O script sempre procura `dataset.json` na própria pasta e grava ali os dois arquivos de saída.

## Configuração do treinamento

Os parâmetros ficam no início de `02_treinamento/train.py`:

```python
LEARNING_RATE = 0.001
MAX_EPOCHS = 500
TOLERANCE = 1e-6
PATIENCE = 10

WEIGHT_INITIALIZATION = "zeros"  # "zeros" ou "random"
RANDOM_WEIGHT_MIN = -0.01
RANDOM_WEIGHT_MAX = 0.01

SHUFFLE = True
SEED = 42
```

Com `WEIGHT_INITIALIZATION = "random"`, os pesos começam com valores dentro da faixa configurada. O `SEED` torna reproduzíveis essa inicialização e o embaralhamento das amostras de treinamento.

O limiar é iniciado internamente em zero e aprendido junto com os pesos. O histórico registra todas as épocas executadas, incluindo as épocas finais contabilizadas pela paciência.
