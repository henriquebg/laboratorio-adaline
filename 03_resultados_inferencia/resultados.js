(function () {
  "use strict";

  // Referências dos elementos preenchidos depois que resultados.json é validado.
  var elements = {
    resultInput: document.getElementById("resultInput"),
    loadResultButton: document.getElementById("loadResultButton"),
    loadResultInlineButton: document.getElementById("loadResultInlineButton"),
    loadState: document.getElementById("loadState"),
    resultsContent: document.getElementById("resultsContent"),
    datasetTitle: document.getElementById("datasetTitle"),
    trainMse: document.getElementById("trainMse"),
    testMse: document.getElementById("testMse"),
    trainAccuracy: document.getElementById("trainAccuracy"),
    testAccuracy: document.getElementById("testAccuracy"),
    finalEpoch: document.getElementById("finalEpoch"),
    lastImprovement: document.getElementById("lastImprovement"),
    stopReason: document.getElementById("stopReason"),
    finalThreshold: document.getElementById("finalThreshold"),
    epochIndicator: document.getElementById("epochIndicator"),
    weightHeatmap: document.getElementById("weightHeatmap"),
    negativeLegend: document.getElementById("negativeLegend"),
    positiveLegend: document.getElementById("positiveLegend"),
    firstEpochButton: document.getElementById("firstEpochButton"),
    playButton: document.getElementById("playButton"),
    lastEpochButton: document.getElementById("lastEpochButton"),
    speedSelect: document.getElementById("speedSelect"),
    epochRange: document.getElementById("epochRange"),
    epochMse: document.getElementById("epochMse"),
    epochMseChange: document.getElementById("epochMseChange"),
    epochWeightChange: document.getElementById("epochWeightChange"),
    epochPatience: document.getElementById("epochPatience"),
    mseChart: document.getElementById("mseChart"),
    chartEpoch: document.getElementById("chartEpoch"),
    chartMse: document.getElementById("chartMse"),
    trainMatrix: document.getElementById("trainMatrix"),
    testMatrix: document.getElementById("testMatrix"),
    predictionTotal: document.getElementById("predictionTotal"),
    predictionGrid: document.getElementById("predictionGrid"),
    inferenceDrawTool: document.getElementById("inferenceDrawTool"),
    inferenceEraseTool: document.getElementById("inferenceEraseTool"),
    clearInferenceButton: document.getElementById("clearInferenceButton"),
    inferenceGrid: document.getElementById("inferenceGrid"),
    predictedClass: document.getElementById("predictedClass"),
    predictedLabel: document.getElementById("predictedLabel"),
    predictedOutput: document.getElementById("predictedOutput"),
    classifyButton: document.getElementById("classifyButton"),
    statusMessage: document.getElementById("statusMessage")
  };

  var result = null;
  var currentIndex = 0;
  var heatmapScale = 1;
  var playbackTimer = null;
  var playing = false;
  var statusTimer = null;
  var inferencePixels = [];
  var inferenceTool = "draw";
  var inferenceDrawing = false;
  var inferenceDrawingValue = 1;

  // Validação e normalização protegem a página contra arquivos incompletos.
  function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function normalizeMetric(metric) {
    if (!metric || typeof metric !== "object") {
      return { count: 0, mse: null, accuracy: null, correct: 0, confusion: [[0, 0], [0, 0]] };
    }
    var confusion = Array.isArray(metric.confusion) ? metric.confusion : [[0, 0], [0, 0]];
    if (confusion.length !== 2 || confusion.some(function (row) { return !Array.isArray(row) || row.length !== 2; })) {
      confusion = [[0, 0], [0, 0]];
    }
    return {
      count: Number(metric.count) || 0,
      mse: metric.mse === null ? null : Number(metric.mse),
      accuracy: metric.accuracy === null ? null : Number(metric.accuracy),
      correct: Number(metric.correct) || 0,
      confusion: confusion.map(function (row) { return row.map(function (value) { return Number(value) || 0; }); })
    };
  }

  function normalizeResult(candidate) {
    if (!candidate || typeof candidate !== "object" || candidate.algorithm !== "adaline") {
      throw new Error("Arquivo de resultados inválido.");
    }
    if (!candidate.dataset || typeof candidate.dataset !== "object") {
      throw new Error("Os dados do experimento não foram encontrados.");
    }
    var resolution = Number(candidate.dataset.resolution);
    if (resolution !== 8 && resolution !== 16) {
      throw new Error("Resolução inválida no arquivo de resultados.");
    }
    var classes = candidate.dataset.classes;
    if (!classes || !String(classes["-1"] || "").trim() || !String(classes["1"] || "").trim()) {
      throw new Error("As categorias não foram encontradas.");
    }
    if (!candidate.model || !Array.isArray(candidate.model.weights)) {
      throw new Error("Os pesos finais não foram encontrados.");
    }
    var expectedLength = resolution * resolution;
    var finalWeights = candidate.model.weights.map(Number);
    if (finalWeights.length !== expectedLength || finalWeights.some(function (weight) { return !Number.isFinite(weight); })) {
      throw new Error("Os pesos finais são incompatíveis com a resolução.");
    }
    var finalThreshold = Number(candidate.model.threshold);
    if (!Number.isFinite(finalThreshold)) {
      throw new Error("O limiar final não foi encontrado.");
    }
    if (!candidate.training || !Array.isArray(candidate.training.history) || candidate.training.history.length === 0) {
      throw new Error("O histórico de épocas não foi encontrado.");
    }

    var history = candidate.training.history.map(function (snapshot, index) {
      if (!snapshot || typeof snapshot !== "object" || !Array.isArray(snapshot.weights)) {
        throw new Error("Estado inválido na época " + (index + 1) + ".");
      }
      var weights = snapshot.weights.map(Number);
      if (weights.length !== expectedLength || weights.some(function (weight) { return !Number.isFinite(weight); })) {
        throw new Error("Pesos inválidos na época " + (index + 1) + ".");
      }
      var mse = Number(snapshot.mse);
      var threshold = Number(snapshot.threshold);
      if (!Number.isFinite(mse) || !Number.isFinite(threshold)) {
        throw new Error("Métricas inválidas na época " + (index + 1) + ".");
      }
      return {
        epoch: Number.isFinite(Number(snapshot.epoch))
			  ? Number(snapshot.epoch)
			  : index,
        mse: mse,
        mseChange: Number(snapshot.mseChange) || 0,
        maxWeightChange: Number(snapshot.maxWeightChange) || 0,
        patienceCount: Number(snapshot.patienceCount) || 0,
        weights: weights,
        threshold: threshold
      };
    });

    var configuration = candidate.configuration && typeof candidate.configuration === "object" ? candidate.configuration : {};
    var metrics = candidate.metrics && typeof candidate.metrics === "object" ? candidate.metrics : {};
    var predictions = Array.isArray(candidate.predictions)
      ? candidate.predictions.map(function (prediction, index) {
        if (!prediction || typeof prediction !== "object") {
          throw new Error("Resultado inválido na entrada " + (index + 1) + ".");
        }
        var pixels = Array.isArray(prediction.pixels) ? prediction.pixels.map(Number) : [];
        if (pixels.length !== expectedLength || pixels.some(function (pixel) { return pixel !== -1 && pixel !== 1; })) {
          throw new Error("Imagem inválida na entrada " + (index + 1) + ".");
        }
        var actualLabel = Number(prediction.actualLabel);
        var predictedLabel = Number(prediction.predictedLabel);
        if ((actualLabel !== -1 && actualLabel !== 1) || (predictedLabel !== -1 && predictedLabel !== 1)) {
          throw new Error("Categoria inválida na entrada " + (index + 1) + ".");
        }
        return {
          id: String(prediction.id || ("entrada-" + (index + 1))),
          name: String(prediction.name || ("Entrada " + (index + 1))),
          split: prediction.split === "test" ? "test" : "train",
          pixels: pixels,
          actualLabel: actualLabel,
          predictedLabel: predictedLabel,
          linearOutput: Number(prediction.linearOutput),
          correct: Boolean(prediction.correct)
        };
      })
      : [];

    return {
      schemaVersion: 1,
      algorithm: "adaline",
      dataset: {
        name: String(candidate.dataset.name || "Dataset"),
        resolution: resolution,
        classes: { "-1": String(classes["-1"]), "1": String(classes["1"]) },
        sampleCount: Number(candidate.dataset.sampleCount) || predictions.length
      },
      configuration: {
        patience: Math.max(1, Number(configuration.patience) || 1)
      },
      model: {
        weights: finalWeights,
        threshold: finalThreshold,
        bias: isFiniteNumber(candidate.model.bias) ? candidate.model.bias : -finalThreshold
      },
      training: {
        executedEpochs: history.length,
        lastSignificantImprovementEpoch: Number(candidate.training.lastSignificantImprovementEpoch) || 0,
        stoppedEarly: Boolean(candidate.training.stoppedEarly),
        stopReason: candidate.training.stopReason === "patience" ? "patience" : "max_epochs",
        history: history
      },
      metrics: {
        train: normalizeMetric(metrics.train),
        test: normalizeMetric(metrics.test)
      },
      predictions: predictions
    };
  }

  // Mensagens e formatação numérica usadas em diferentes cartões.
  function notify(message, isError) {
    window.clearTimeout(statusTimer);
    elements.statusMessage.textContent = message;
    elements.statusMessage.classList.toggle("error", Boolean(isError));
    elements.statusMessage.hidden = false;
    statusTimer = window.setTimeout(function () {
      elements.statusMessage.hidden = true;
    }, 3200);
  }

  function formatScientific(value) {
    if (value === null || !Number.isFinite(Number(value))) return "—";
    return Number(value).toExponential(4);
  }

  function formatOutput(value) {
    if (!Number.isFinite(Number(value))) return "—";
    var number = Number(value);
    if (number !== 0 && (Math.abs(number) < 0.0001 || Math.abs(number) >= 10000)) {
      return number.toExponential(5);
    }
    return number.toFixed(6);
  }

  function formatSigned(value) {
    if (!Number.isFinite(Number(value))) return "—";
    var number = Number(value);
    return (number > 0 ? "+" : "") + number.toExponential(3);
  }

  function formatPercent(value) {
    if (value === null || !Number.isFinite(Number(value))) return "—";
    return (Number(value) * 100).toFixed(1).replace(".", ",") + "%";
  }

  function classNameFor(label) {
    return result.dataset.classes[String(label)];
  }

  // Os canvases acompanham a densidade da tela para manter traços nítidos.
  function resizeCanvas(canvas) {
    var rectangle = canvas.getBoundingClientRect();
    var width = Math.max(1, rectangle.width);
    var height = Math.max(1, rectangle.height);
    var density = Math.max(1, window.devicePixelRatio || 1);
    var pixelWidth = Math.round(width * density);
    var pixelHeight = Math.round(height * density);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    var context = canvas.getContext("2d");
    context.setTransform(density, 0, 0, density, 0, 0);
    return { context: context, width: width, height: height };
  }

  function mixColor(from, to, amount) {
    var clamped = Math.max(0, Math.min(1, amount));
    var red = Math.round(from[0] + (to[0] - from[0]) * clamped);
    var green = Math.round(from[1] + (to[1] - from[1]) * clamped);
    var blue = Math.round(from[2] + (to[2] - from[2]) * clamped);
    return "rgb(" + red + ", " + green + ", " + blue + ")";
  }

  function weightColor(value) {
    var negative = [214, 107, 99];
    var neutral = [246, 244, 248];
    var positive = [35, 136, 125];
    var normalized = Math.max(-1, Math.min(1, value / heatmapScale));
    return normalized < 0
      ? mixColor(neutral, negative, Math.abs(normalized))
      : mixColor(neutral, positive, normalized);
  }

  function renderHeatmap() {
    if (!result) return;
    var canvas = resizeCanvas(elements.weightHeatmap);
    var context = canvas.context;
    var snapshot = result.training.history[currentIndex];
    var resolution = result.dataset.resolution;
    var cellWidth = canvas.width / resolution;
    var cellHeight = canvas.height / resolution;
    context.clearRect(0, 0, canvas.width, canvas.height);

    snapshot.weights.forEach(function (weight, index) {
      var column = index % resolution;
      var row = Math.floor(index / resolution);
      context.fillStyle = weightColor(weight);
      context.fillRect(
        column * cellWidth + 0.5,
        row * cellHeight + 0.5,
        Math.max(0, cellWidth - 1),
        Math.max(0, cellHeight - 1)
      );
    });
  }

  function drawMseChart() {
    if (!result) return;
    var canvas = resizeCanvas(elements.mseChart);
    var context = canvas.context;
    var width = canvas.width;
    var height = canvas.height;
    var margin = { top: 18, right: 18, bottom: 38, left: 58 };
    var plotWidth = Math.max(1, width - margin.left - margin.right);
    var plotHeight = Math.max(1, height - margin.top - margin.bottom);
    var history = result.training.history;
    var logValues = history.map(function (snapshot) {
      return Math.log10(Math.max(snapshot.mse, 1e-16));
    });
    var minLog = Math.min.apply(null, logValues);
    var maxLog = Math.max.apply(null, logValues);
    if (Math.abs(maxLog - minLog) < 1e-9) {
      minLog -= 0.5;
      maxLog += 0.5;
    }
    var xFor = function (index) {
      return margin.left + (history.length === 1 ? plotWidth / 2 : (index / (history.length - 1)) * plotWidth);
    };
    var yFor = function (logValue) {
      return margin.top + ((maxLog - logValue) / (maxLog - minLog)) * plotHeight;
    };

    context.clearRect(0, 0, width, height);
    context.font = "10px Inter, system-ui, sans-serif";
    context.textBaseline = "middle";

    for (var gridIndex = 0; gridIndex <= 4; gridIndex += 1) {
      var ratio = gridIndex / 4;
      var y = margin.top + ratio * plotHeight;
      var logValue = maxLog - ratio * (maxLog - minLog);
      context.strokeStyle = "#e7e3eb";
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(margin.left, y);
      context.lineTo(width - margin.right, y);
      context.stroke();
      context.fillStyle = "#777184";
      context.textAlign = "right";
      context.fillText(Math.pow(10, logValue).toExponential(1), margin.left - 8, y);
    }

    context.fillStyle = "#777184";
    context.textAlign = "left";
    context.fillText(String(history[0].epoch), margin.left, height - 15);
    context.textAlign = "right";
    context.fillText(String(history[history.length - 1].epoch), width - margin.right, height - 15);

    context.strokeStyle = "#514579";
    context.lineWidth = 2.5;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.beginPath();
    logValues.forEach(function (logValue, index) {
      var x = xFor(index);
      var y = yFor(logValue);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();

    var currentX = xFor(currentIndex);
    var currentY = yFor(logValues[currentIndex]);
    context.strokeStyle = "rgba(81, 69, 121, 0.25)";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(currentX, margin.top);
    context.lineTo(currentX, margin.top + plotHeight);
    context.stroke();
    context.fillStyle = "#514579";
    context.beginPath();
    context.arc(currentX, currentY, 5, 0, Math.PI * 2);
    context.fill();
    context.fillStyle = "#ffffff";
    context.beginPath();
    context.arc(currentX, currentY, 2, 0, Math.PI * 2);
    context.fill();
  }

  function renderEpoch() {
    if (!result) return;
    var snapshot = result.training.history[currentIndex];
    var finalSnapshot = result.training.history[result.training.history.length - 1];
    elements.epochRange.value = String(currentIndex);
    elements.epochIndicator.textContent =
	  snapshot.epoch === 0
		? "Inicialização"
		: "Época " + snapshot.epoch + " de " + finalSnapshot.epoch;
    elements.epochMse.textContent = formatScientific(snapshot.mse);
    elements.epochMseChange.textContent = formatSigned(snapshot.mseChange);
    elements.epochWeightChange.textContent = formatScientific(snapshot.maxWeightChange);
    elements.epochPatience.textContent = snapshot.patienceCount + " de " + result.configuration.patience;
    elements.chartEpoch.textContent =
						  snapshot.epoch === 0
							? "Inicialização"
							: "Época " + snapshot.epoch;
    elements.chartMse.textContent = "MSE " + formatScientific(snapshot.mse);
    renderHeatmap();
    drawMseChart();
  }

  // Controle de reprodução das épocas efetivamente registradas pelo Python.
  function stopPlayback() {
    playing = false;
    window.clearTimeout(playbackTimer);
    playbackTimer = null;
    elements.playButton.textContent = "Reproduzir";
  }

  function playbackDelay() {
    var speed = Number(elements.speedSelect.value) || 1;
    var baseDelay = Math.max(16, Math.min(180, 8000 / result.training.history.length));
    return baseDelay / speed;
  }

  function scheduleNextFrame() {
    if (!playing || !result) return;
    playbackTimer = window.setTimeout(function () {
      if (currentIndex >= result.training.history.length - 1) {
        stopPlayback();
        return;
      }
      currentIndex += 1;
      renderEpoch();
      scheduleNextFrame();
    }, playbackDelay());
  }

  function startPlayback() {
    if (!result || result.training.history.length < 2) return;
    stopPlayback();
    if (currentIndex >= result.training.history.length - 1) currentIndex = 0;
    playing = true;
    elements.playButton.textContent = "Pausar";
    renderEpoch();
    scheduleNextFrame();
  }

  function textCell(text, className) {
    var cell = document.createElement("td");
    cell.textContent = text;
    if (className) cell.className = className;
    return cell;
  }

  // Matrizes com linhas reais e colunas previstas na ordem -1, +1.
  function renderMatrix(container, metric) {
    container.innerHTML = "";
    if (!metric.count) {
      var empty = document.createElement("div");
      empty.className = "matrix-empty";
      empty.textContent = "Sem entradas.";
      container.appendChild(empty);
      return;
    }

    var table = document.createElement("table");
    table.className = "confusion-table";
    var header = document.createElement("tr");
    header.appendChild(document.createElement("th"));
    [-1, 1].forEach(function (label) {
      var heading = document.createElement("th");
      heading.textContent = "Prev. " + (label === -1 ? "−1" : "+1");
      heading.title = classNameFor(label);
      header.appendChild(heading);
    });
    table.appendChild(header);

    metric.confusion.forEach(function (row, rowIndex) {
      var tableRow = document.createElement("tr");
      var labelCell = document.createElement("th");
      labelCell.textContent = "Real " + (rowIndex === 0 ? "−1" : "+1");
      labelCell.title = classNameFor(rowIndex === 0 ? -1 : 1);
      tableRow.appendChild(labelCell);
      row.forEach(function (value, columnIndex) {
        tableRow.appendChild(textCell(String(value), rowIndex === columnIndex ? "correct" : "error"));
      });
      table.appendChild(tableRow);
    });
    container.appendChild(table);
  }

  // Cria uma miniatura compacta com a mesma codificação bipolar do editor.
  function createPredictionThumbnail(prediction) {
    var thumbnail = document.createElement("div");
    thumbnail.className = "prediction-thumbnail";
    thumbnail.style.setProperty("--resolution", String(result.dataset.resolution));
    thumbnail.setAttribute("aria-hidden", "true");

    prediction.pixels.forEach(function (pixel) {
      var point = document.createElement("i");
      point.className = "prediction-pixel" + (pixel === 1 ? " filled" : "");
      thumbnail.appendChild(point);
    });
    return thumbnail;
  }

  // Mostra imagem, conjunto, esperado, previsto, saída e acerto/erro em um cartão.
  function renderPredictions() {
    elements.predictionGrid.innerHTML = "";
    elements.predictionTotal.textContent = result.predictions.length + (result.predictions.length === 1 ? " entrada" : " entradas");

    result.predictions.forEach(function (prediction) {
      var card = document.createElement("article");
      card.className = "prediction-card " + (prediction.correct ? "correct" : "error");
      card.appendChild(createPredictionThumbnail(prediction));

      var content = document.createElement("div");
      content.className = "prediction-card-content";

      var name = document.createElement("strong");
      name.className = "prediction-name";
      name.textContent = prediction.name;

      var split = document.createElement("span");
      split.className = "prediction-split";
      split.textContent = prediction.split === "train" ? "Treinamento" : "Teste";

      var comparison = document.createElement("div");
      comparison.className = "prediction-comparison";
      var actual = document.createElement("span");
      actual.textContent = "Esperada: " + classNameFor(prediction.actualLabel);
      var predicted = document.createElement("strong");
      predicted.textContent = "Prevista: " + classNameFor(prediction.predictedLabel);
      comparison.appendChild(actual);
      comparison.appendChild(predicted);

      var footer = document.createElement("div");
      footer.className = "prediction-footer";
      var chip = document.createElement("span");
      chip.className = "result-chip " + (prediction.correct ? "correct" : "error");
      chip.textContent = prediction.correct ? "Acertou" : "Errou";
      var output = document.createElement("span");
      output.className = "prediction-output";
      output.textContent = "z = " + formatOutput(prediction.linearOutput);
      footer.appendChild(chip);
      footer.appendChild(output);

      content.appendChild(name);
      content.appendChild(split);
      content.appendChild(comparison);
      content.appendChild(footer);
      card.appendChild(content);
      elements.predictionGrid.appendChild(card);
    });
  }

  // Estado e desenho da nova inferência.
  function blankPixels(resolution) {
    return Array.from({ length: resolution * resolution }, function () { return -1; });
  }

  function resetInferenceResult() {
    elements.predictedClass.textContent = "—";
    elements.predictedLabel.textContent = "—";
    elements.predictedOutput.textContent = "—";
  }

  function paintInferenceCell(index, value) {
    if (index < 0 || index >= inferencePixels.length || inferencePixels[index] === value) return;
    inferencePixels[index] = value;
    var cell = elements.inferenceGrid.querySelector('[data-index="' + index + '"]');
    if (cell) {
      cell.classList.toggle("filled", value === 1);
      cell.setAttribute("aria-pressed", value === 1 ? "true" : "false");
    }
    resetInferenceResult();
  }

  function renderInferenceGrid() {
    elements.inferenceGrid.innerHTML = "";
    elements.inferenceGrid.style.setProperty("--resolution", String(result.dataset.resolution));
    inferencePixels.forEach(function (pixel, index) {
      var row = Math.floor(index / result.dataset.resolution) + 1;
      var column = (index % result.dataset.resolution) + 1;
      var cell = document.createElement("button");
      cell.type = "button";
      cell.className = "pixel-cell" + (pixel === 1 ? " filled" : "");
      cell.dataset.index = String(index);
      cell.setAttribute("role", "gridcell");
      cell.setAttribute("aria-label", "Linha " + row + ", coluna " + column);
      cell.setAttribute("aria-pressed", pixel === 1 ? "true" : "false");
      cell.addEventListener("pointerdown", function (event) {
        event.preventDefault();
        inferenceDrawing = true;
        inferenceDrawingValue = inferenceTool === "draw" ? 1 : -1;
        paintInferenceCell(index, inferenceDrawingValue);
      });
      cell.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          paintInferenceCell(index, inferenceTool === "draw" ? 1 : -1);
        }
      });
      elements.inferenceGrid.appendChild(cell);
    });
  }

  function setInferenceTool(tool) {
    inferenceTool = tool;
    var drawActive = tool === "draw";
    elements.inferenceDrawTool.classList.toggle("active", drawActive);
    elements.inferenceEraseTool.classList.toggle("active", !drawActive);
    elements.inferenceDrawTool.setAttribute("aria-pressed", drawActive ? "true" : "false");
    elements.inferenceEraseTool.setAttribute("aria-pressed", drawActive ? "false" : "true");
  }

  function classifyInference() {
    if (!result) return;
    var output = -result.model.threshold;
    result.model.weights.forEach(function (weight, index) {
      output += weight * inferencePixels[index];
    });
    var label = output >= 0 ? 1 : -1;
    elements.predictedClass.textContent = classNameFor(label);
    elements.predictedLabel.textContent = label === -1 ? "Categoria −1" : "Categoria +1";
    elements.predictedOutput.textContent = formatOutput(output);
  }

  // Preenche todas as seções com um resultado já normalizado.
  function renderResult() {
    stopPlayback();
    elements.loadState.hidden = true;
    elements.resultsContent.hidden = false;
    elements.datasetTitle.textContent = result.dataset.name + " · " + result.dataset.resolution + " × " + result.dataset.resolution;
    elements.trainMse.textContent = formatScientific(result.metrics.train.mse);
    elements.testMse.textContent = formatScientific(result.metrics.test.mse);
    elements.trainAccuracy.textContent = formatPercent(result.metrics.train.accuracy);
    elements.testAccuracy.textContent = formatPercent(result.metrics.test.accuracy);
    elements.finalEpoch.textContent = String(result.training.history[result.training.history.length - 1].epoch);
    elements.lastImprovement.textContent = "Época " + result.training.lastSignificantImprovementEpoch;
    elements.stopReason.textContent = result.training.stopReason === "patience" ? "Paciência atingida" : "Máximo de épocas";
    elements.finalThreshold.textContent = formatOutput(result.model.threshold);
    elements.negativeLegend.textContent = "−1 · " + result.dataset.classes["-1"];
    elements.positiveLegend.textContent = "+1 · " + result.dataset.classes["1"];

    currentIndex = 0;
    heatmapScale = Math.max.apply(null, result.training.history.reduce(function (values, snapshot) {
      return values.concat(snapshot.weights.map(Math.abs));
    }, [1e-12]));
    elements.epochRange.min = "0";
    elements.epochRange.max = String(result.training.history.length - 1);
    elements.epochRange.value = "0";

    renderMatrix(elements.trainMatrix, result.metrics.train);
    renderMatrix(elements.testMatrix, result.metrics.test);
    renderPredictions();

    inferencePixels = blankPixels(result.dataset.resolution);
    setInferenceTool("draw");
    resetInferenceResult();
    renderInferenceGrid();
    renderEpoch();
    //window.setTimeout(startPlayback, 250);
  }

  function loadResultFile(file) {
    if (!file) return;
    var reader = new FileReader();
    reader.addEventListener("load", function () {
      try {
        result = normalizeResult(JSON.parse(String(reader.result)));
        renderResult();
        notify("Resultados carregados.");
      } catch (error) {
        result = null;
        stopPlayback();
        notify(error instanceof Error ? error.message : "Não foi possível carregar o arquivo.", true);
      } finally {
        elements.resultInput.value = "";
      }
    });
    reader.readAsText(file);
  }

  // Seleção do arquivo e controles do player.
  elements.loadResultButton.addEventListener("click", function () { elements.resultInput.click(); });
  elements.loadResultInlineButton.addEventListener("click", function () { elements.resultInput.click(); });
  elements.resultInput.addEventListener("change", function () { loadResultFile(elements.resultInput.files[0]); });

  elements.firstEpochButton.addEventListener("click", function () {
    stopPlayback();
    currentIndex = 0;
    renderEpoch();
  });

  elements.lastEpochButton.addEventListener("click", function () {
    if (!result) return;
    stopPlayback();
    currentIndex = result.training.history.length - 1;
    renderEpoch();
  });

  elements.playButton.addEventListener("click", function () {
    if (playing) stopPlayback();
    else startPlayback();
  });

  elements.speedSelect.addEventListener("change", function () {
    if (playing) {
      window.clearTimeout(playbackTimer);
      scheduleNextFrame();
    }
  });

  elements.epochRange.addEventListener("input", function () {
    if (!result) return;
    stopPlayback();
    currentIndex = Number(elements.epochRange.value);
    renderEpoch();
  });

  // Ferramentas da imagem usada para uma nova inferência.
  elements.inferenceDrawTool.addEventListener("click", function () { setInferenceTool("draw"); });
  elements.inferenceEraseTool.addEventListener("click", function () { setInferenceTool("erase"); });
  elements.clearInferenceButton.addEventListener("click", function () {
    if (!result) return;
    inferencePixels = blankPixels(result.dataset.resolution);
    renderInferenceGrid();
    resetInferenceResult();
  });
  elements.classifyButton.addEventListener("click", classifyInference);

  // O ponteiro pode continuar o traço ao cruzar várias células rapidamente.
  document.addEventListener("pointermove", function (event) {
    if (!inferenceDrawing) return;
    var target = document.elementFromPoint(event.clientX, event.clientY);
    var cell = target && target.closest ? target.closest(".pixel-cell") : null;
    if (cell && elements.inferenceGrid.contains(cell)) {
      event.preventDefault();
      paintInferenceCell(Number(cell.dataset.index), inferenceDrawingValue);
    }
  }, { passive: false });

  document.addEventListener("pointerup", function () { inferenceDrawing = false; });
  document.addEventListener("pointercancel", function () { inferenceDrawing = false; });

  // Redesenha os gráficos após uma mudança de largura da janela.
  var resizeTimer = null;
  window.addEventListener("resize", function () {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(function () {
      if (result) renderEpoch();
    }, 100);
  });
})();
