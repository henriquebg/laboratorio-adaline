"""Treina um único neurônio Adaline a partir do dataset.json local."""

from __future__ import annotations

import json
import math
import pickle
import random
import sys
from pathlib import Path
from typing import Any


# -----------------------------------------------------------------------------
# PARÂMETROS DO TREINAMENTO
# Estes são os únicos valores que precisam ser alterados para configurar o teste.
# -----------------------------------------------------------------------------

LEARNING_RATE = 0.001
MAX_EPOCHS = 500
TOLERANCE = 1e-6
PATIENCE = 10

# A inicialização padrão é por zeros. A alternativa aceita é "random".
WEIGHT_INITIALIZATION = "random"
RANDOM_WEIGHT_MIN = -0.01
RANDOM_WEIGHT_MAX = 0.01

# A semente torna reproduzíveis o shuffle e a inicialização aleatória.
SHUFFLE = True
SEED = 42


# Os arquivos de entrada e saída ficam sempre na pasta deste script.
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.json"
RESULTS_PATH = BASE_DIR / "resultados.json"
MODEL_PATH = BASE_DIR / "modelo.pkl"


class DatasetError(ValueError):
    """Indica um problema de configuração ou de conteúdo do dataset."""


def validate_configuration() -> None:
    """Valida os parâmetros declarados no início do arquivo."""
    if not math.isfinite(LEARNING_RATE) or LEARNING_RATE <= 0:
        raise DatasetError("LEARNING_RATE deve ser maior que zero.")
    if not isinstance(MAX_EPOCHS, int) or MAX_EPOCHS < 1:
        raise DatasetError("MAX_EPOCHS deve ser um inteiro maior que zero.")
    if not math.isfinite(TOLERANCE) or TOLERANCE < 0:
        raise DatasetError("TOLERANCE deve ser maior ou igual a zero.")
    if not isinstance(PATIENCE, int) or PATIENCE < 1:
        raise DatasetError("PATIENCE deve ser um inteiro maior que zero.")
    if WEIGHT_INITIALIZATION not in ("zeros", "random"):
        raise DatasetError('WEIGHT_INITIALIZATION deve ser "zeros" ou "random".')
    if RANDOM_WEIGHT_MIN >= RANDOM_WEIGHT_MAX:
        raise DatasetError("RANDOM_WEIGHT_MIN deve ser menor que RANDOM_WEIGHT_MAX.")
    if not isinstance(SHUFFLE, bool):
        raise DatasetError("SHUFFLE deve ser True ou False.")
    if not isinstance(SEED, int):
        raise DatasetError("SEED deve ser um número inteiro.")


def load_dataset(path: Path) -> dict[str, Any]:
    """Lê e normaliza o dataset exportado pelo editor de entradas."""
    if not path.is_file():
        raise DatasetError(
            f"Dataset não encontrado. Coloque dataset.json em: {path.parent}"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DatasetError(
            f"JSON inválido: linha {error.lineno}, coluna {error.colno}."
        ) from error

    if not isinstance(raw, dict):
        raise DatasetError("O dataset precisa ser um objeto JSON.")

    resolution = raw.get("resolution")
    if resolution not in (8, 16):
        raise DatasetError("A resolução deve ser 8 ou 16.")

    classes = raw.get("classes")
    if not isinstance(classes, dict):
        raise DatasetError("As categorias não foram encontradas.")
    negative_class = str(classes.get("-1", "")).strip()
    positive_class = str(classes.get("1", "")).strip()
    if not negative_class or not positive_class:
        raise DatasetError("As duas categorias precisam ter nome.")

    raw_samples = raw.get("samples")
    if not isinstance(raw_samples, list):
        raise DatasetError("A lista de entradas não foi encontrada.")

    pixel_count = resolution * resolution
    samples: list[dict[str, Any]] = []
    for index, raw_sample in enumerate(raw_samples, start=1):
        if not isinstance(raw_sample, dict):
            raise DatasetError(f"Entrada {index} inválida.")

        label = raw_sample.get("label")
        split = raw_sample.get("split")
        raw_pixels = raw_sample.get("pixels")
        if isinstance(label, bool) or label not in (-1, 1):
            raise DatasetError(f"Categoria inválida na entrada {index}.")
        if split not in ("train", "test"):
            raise DatasetError(f"Uso inválido na entrada {index}.")
        if not isinstance(raw_pixels, list) or len(raw_pixels) != pixel_count:
            raise DatasetError(f"Quantidade de pixels inválida na entrada {index}.")
        if any(
            isinstance(pixel, bool) or pixel not in (-1, 1)
            for pixel in raw_pixels
        ):
            raise DatasetError(
                f"Os pixels da entrada {index} devem conter somente -1 e +1."
            )

        samples.append(
            {
                "id": str(raw_sample.get("id") or f"entrada-{index:03d}"),
                "name": str(
                    raw_sample.get("name") or f"Entrada {index}"
                ).strip()
                or f"Entrada {index}",
                "label": int(label),
                "split": split,
                "pixels": [int(pixel) for pixel in raw_pixels],
            }
        )

    # O Adaline precisa receber exemplos das duas categorias durante o aprendizado.
    train_labels = {
        sample["label"] for sample in samples if sample["split"] == "train"
    }
    if train_labels != {-1, 1}:
        raise DatasetError(
            "O treinamento precisa de ao menos uma entrada de cada categoria."
        )

    return {
        "schemaVersion": 1,
        "name": str(raw.get("name") or "Meu dataset").strip() or "Meu dataset",
        "resolution": resolution,
        "classes": {"-1": negative_class, "1": positive_class},
        "samples": samples,
    }


def initialize_weights(input_count: int, generator: random.Random) -> list[float]:
    """Cria os pesos iniciais conforme a opção WEIGHT_INITIALIZATION."""
    if WEIGHT_INITIALIZATION == "zeros":
        return [0.0] * input_count
    return [
        generator.uniform(RANDOM_WEIGHT_MIN, RANDOM_WEIGHT_MAX)
        for _ in range(input_count)
    ]


def linear_output(
    weights: list[float], threshold: float, pixels: list[int]
) -> float:
    """Calcula a saída linear do neurônio antes da decisão de classe."""
    return sum(weight * pixel for weight, pixel in zip(weights, pixels)) - threshold


def evaluate(
    samples: list[dict[str, Any]],
    weights: list[float],
    threshold: float,
) -> dict[str, Any]:
    """Calcula MSE, acurácia e matriz de confusão para um conjunto."""
    confusion = [[0, 0], [0, 0]]
    squared_error = 0.0
    correct = 0

    for sample in samples:
        output = linear_output(weights, threshold, sample["pixels"])
        error = sample["label"] - output
        prediction = 1 if output >= 0 else -1
        squared_error += error * error
        if prediction == sample["label"]:
            correct += 1

        actual_index = 0 if sample["label"] == -1 else 1
        predicted_index = 0 if prediction == -1 else 1
        confusion[actual_index][predicted_index] += 1

    total = len(samples)
    return {
        "count": total,
        "mse": squared_error / total if total else None,
        "accuracy": correct / total if total else None,
        "correct": correct,
        "confusion": confusion,
    }


def train(dataset: dict[str, Any]) -> dict[str, Any]:
    """Treina o Adaline e guarda cada época realmente executada."""
    train_samples = [
        sample for sample in dataset["samples"] if sample["split"] == "train"
    ]
    test_samples = [
        sample for sample in dataset["samples"] if sample["split"] == "test"
    ]

    # O mesmo gerador torna repetíveis a inicialização aleatória e o shuffle.
    random_generator = random.Random(SEED)
    weights = initialize_weights(
        dataset["resolution"] * dataset["resolution"], random_generator
    )

    # O limiar é interno, começa em zero e é atualizado junto com os pesos.
    threshold = 0.0
    initial_mse = evaluate(train_samples, weights, threshold)["mse"]
    previous_mse = initial_mse
    best_mse = initial_mse
    last_significant_improvement_epoch = 0
    patience_count = 0
    history: list[dict[str, Any]] = [
    {
        "epoch": 0,
        "mse": initial_mse,
        "mseChange": 0.0,
        "maxWeightChange": 0.0,
        "patienceCount": 0,
        "weights": weights.copy(),
        "threshold": threshold,
    }]

    stopped_early = False

    for epoch in range(1, MAX_EPOCHS + 1):
        order = list(range(len(train_samples)))
        if SHUFFLE:
            random_generator.shuffle(order)

        previous_weights = weights.copy()

        # Somente entradas de treinamento atualizam o modelo.
        for sample_index in order:
            sample = train_samples[sample_index]
            output = linear_output(weights, threshold, sample["pixels"])
            error = sample["label"] - output
            adjustment = LEARNING_RATE * error

            for weight_index, pixel in enumerate(sample["pixels"]):
                weights[weight_index] += adjustment * pixel
            threshold -= adjustment

        evaluation = evaluate(train_samples, weights, threshold)
        mse = evaluation["mse"]
        if mse is None or not math.isfinite(mse) or not math.isfinite(threshold):
            raise DatasetError(
                "O treinamento divergiu. Revise o dataset ou a taxa de aprendizagem."
            )
        if any(not math.isfinite(weight) for weight in weights):
            raise DatasetError(
                "O treinamento divergiu. Revise o dataset ou a taxa de aprendizagem."
            )

        mse_change = previous_mse - mse
        max_weight_change = max(
            abs(current - previous)
            for current, previous in zip(weights, previous_weights)
        )

        # A paciência é zerada apenas quando a melhora supera a tolerância.
        if best_mse - mse > TOLERANCE:
            best_mse = mse
            last_significant_improvement_epoch = epoch
            patience_count = 0
        else:
            patience_count += 1

        # O quadro é salvo antes da parada para manter as épocas finais da paciência.
        history.append(
            {
                "epoch": epoch,
                "mse": mse,
                "mseChange": mse_change,
                "maxWeightChange": max_weight_change,
                "patienceCount": patience_count,
                "weights": weights.copy(),
                "threshold": threshold,
            }
        )
        previous_mse = mse

        if patience_count >= PATIENCE:
            stopped_early = True
            break

    train_metrics = evaluate(train_samples, weights, threshold)
    test_metrics = evaluate(test_samples, weights, threshold)

    # As imagens são mantidas nas previsões para formar os cartões do resultado.
    predictions = []
    for sample in dataset["samples"]:
        output = linear_output(weights, threshold, sample["pixels"])
        predicted_label = 1 if output >= 0 else -1
        predictions.append(
            {
                "id": sample["id"],
                "name": sample["name"],
                "split": sample["split"],
                "pixels": sample["pixels"],
                "actualLabel": sample["label"],
                "predictedLabel": predicted_label,
                "linearOutput": output,
                "correct": predicted_label == sample["label"],
            }
        )

    return {
        "schemaVersion": 1,
        "algorithm": "adaline",
        "dataset": {
            "name": dataset["name"],
            "resolution": dataset["resolution"],
            "classes": dataset["classes"],
            "sampleCount": len(dataset["samples"]),
        },
        "configuration": {
            "learningRate": LEARNING_RATE,
            "maxEpochs": MAX_EPOCHS,
            "tolerance": TOLERANCE,
            "patience": PATIENCE,
            "weightInitialization": WEIGHT_INITIALIZATION,
            "randomWeightMin": RANDOM_WEIGHT_MIN,
            "randomWeightMax": RANDOM_WEIGHT_MAX,
            "seed": SEED,
            "shuffle": SHUFFLE,
        },
        "model": {
            "weights": weights,
            "threshold": threshold,
            "bias": -threshold,
        },
        "training": {
            "initialMse": initial_mse,
            "executedEpochs": len(history) - 1,
            "lastSignificantImprovementEpoch": (
                last_significant_improvement_epoch
            ),
            "stoppedEarly": stopped_early,
            "stopReason": "patience" if stopped_early else "max_epochs",
            "history": history,
        },
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
        },
        "predictions": predictions,
    }


def format_results_json(result: dict[str, Any]) -> str:
    """Formata pesos e pixels em uma linha e mantém o restante indentado."""
    compact_arrays: list[tuple[str, list[Any]]] = []

    def replace_arrays(value: Any) -> Any:
        """Substitui temporariamente apenas listas ligadas às chaves desejadas."""
        if isinstance(value, dict):
            formatted: dict[str, Any] = {}
            for key, child in value.items():
                if key in {"weights", "pixels"} and isinstance(child, list):
                    marker = f"__ADALINE_COMPACT_ARRAY_{len(compact_arrays)}__"
                    compact_arrays.append((marker, child))
                    formatted[key] = marker
                else:
                    formatted[key] = replace_arrays(child)
            return formatted
        if isinstance(value, list):
            return [replace_arrays(child) for child in value]
        return value

    text = json.dumps(
        replace_arrays(result),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    for marker, values in compact_arrays:
        compact_text = json.dumps(values, ensure_ascii=False, separators=(", ", ": "))
        text = text.replace(json.dumps(marker), compact_text)
    return text


def write_outputs(result: dict[str, Any]) -> None:
    """Grava o relatório JSON e o modelo pickle como arquivos independentes."""
    RESULTS_PATH.write_text(
        format_results_json(result),
        encoding="utf-8",
    )

    # O pickle contém apenas o modelo final e seus metadados essenciais.
    model = {
        "schemaVersion": 1,
        "algorithm": "adaline",
        "dataset": result["dataset"],
        "configuration": result["configuration"],
        "weights": result["model"]["weights"],
        "threshold": result["model"]["threshold"],
        "bias": result["model"]["bias"],
        "trainedEpochs": result["training"]["executedEpochs"],
    }
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> int:
    """Executa o fluxo completo usando somente a pasta do próprio script."""
    try:
        validate_configuration()
        dataset = load_dataset(DATASET_PATH)
        result = train(dataset)
        write_outputs(result)
    except (DatasetError, OSError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1

    print("Treinamento concluído.")
    print(f"Épocas executadas: {result['training']['executedEpochs']}")
    print(
        "Última melhoria relevante: "
        f"{result['training']['lastSignificantImprovementEpoch']}"
    )
    print(f"Resultados: {RESULTS_PATH}")
    print(f"Modelo: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
