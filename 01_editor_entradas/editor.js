(function () {
  "use strict";

  // O navegador usa esta chave para restaurar o dataset ao reabrir a página.
  var STORAGE_KEY = "laboratorio-adaline-dataset-v1";
  var statusTimer = null;

  // Referências dos controles atualizados pelo código.
  var elements = {
    datasetName: document.getElementById("datasetName"),
    negativeClass: document.getElementById("negativeClass"),
    positiveClass: document.getElementById("positiveClass"),
    resolution: document.getElementById("resolution"),
    negativeCountName: document.getElementById("negativeCountName"),
    positiveCountName: document.getElementById("positiveCountName"),
    negativeTrainCount: document.getElementById("negativeTrainCount"),
    negativeTestCount: document.getElementById("negativeTestCount"),
    positiveTrainCount: document.getElementById("positiveTrainCount"),
    positiveTestCount: document.getElementById("positiveTestCount"),
    negativeChoiceName: document.getElementById("negativeChoiceName"),
    positiveChoiceName: document.getElementById("positiveChoiceName"),
    editorPanel: document.querySelector(".editor-panel"),
    pixelGrid: document.getElementById("pixelGrid"),
    entryName: document.getElementById("entryName"),
    splitSelector: document.getElementById("splitSelector"),
    categorySelector: document.getElementById("categorySelector"),
    drawTool: document.getElementById("drawTool"),
    eraseTool: document.getElementById("eraseTool"),
    clearDrawingButton: document.getElementById("clearDrawingButton"),
    noiseAmount: document.getElementById("noiseAmount"),
    noiseValue: document.getElementById("noiseValue"),
    addNoiseButton: document.getElementById("addNoiseButton"),
    newEntryButton: document.getElementById("newEntryButton"),
    saveEntryButton: document.getElementById("saveEntryButton"),
    cancelEditButton: document.getElementById("cancelEditButton"),
    entryTotal: document.getElementById("entryTotal"),
    emptyState: document.getElementById("emptyState"),
    entryList: document.getElementById("entryList"),
    importInput: document.getElementById("importInput"),
    importButton: document.getElementById("importButton"),
    exportButton: document.getElementById("exportButton"),
    statusMessage: document.getElementById("statusMessage")
  };

  // Estrutura mínima de um dataset novo.
  function defaultProject() {
    return {
      schemaVersion: 1,
      name: "Meu dataset",
      resolution: 16,
      classes: { "-1": "Categoria A", "1": "Categoria B" },
      samples: []
    };
  }

  function blankPixels(resolution) {
    return Array.from({ length: resolution * resolution }, function () { return -1; });
  }

  function makeId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
  }

  function normalizeProject(candidate) {
    if (!candidate || typeof candidate !== "object") {
      throw new Error("Arquivo de dataset inválido.");
    }
    var resolution = Number(candidate.resolution);
    if (resolution !== 8 && resolution !== 16) {
      throw new Error("A resolução deve ser 8 × 8 ou 16 × 16.");
    }
    if (!candidate.classes || typeof candidate.classes !== "object") {
      throw new Error("As categorias não foram encontradas.");
    }
    var negativeClass = String(candidate.classes["-1"] || "").trim();
    var positiveClass = String(candidate.classes["1"] || "").trim();
    if (!negativeClass || !positiveClass) {
      throw new Error("As duas categorias precisam ter nome.");
    }
    if (!Array.isArray(candidate.samples)) {
      throw new Error("A lista de entradas não foi encontrada.");
    }
    var expectedLength = resolution * resolution;
    var samples = candidate.samples.map(function (sample, index) {
      if (!sample || typeof sample !== "object") {
        throw new Error("Entrada " + (index + 1) + " inválida.");
      }
      var label = Number(sample.label);
      if (label !== -1 && label !== 1) {
        throw new Error("Categoria inválida na entrada " + (index + 1) + ".");
      }
      if (sample.split !== "train" && sample.split !== "test") {
        throw new Error("Uso inválido na entrada " + (index + 1) + ".");
      }
      if (!Array.isArray(sample.pixels) || sample.pixels.length !== expectedLength) {
        throw new Error("Quantidade de pixels inválida na entrada " + (index + 1) + ".");
      }
      var pixels = sample.pixels.map(function (pixel) { return Number(pixel); });
      if (pixels.some(function (pixel) { return pixel !== -1 && pixel !== 1; })) {
        throw new Error("Os pixels devem conter somente −1 e +1.");
      }
      return {
        id: String(sample.id || makeId()),
        name: String(sample.name || ("Entrada " + (index + 1))).trim() || ("Entrada " + (index + 1)),
        label: label,
        split: sample.split,
        pixels: pixels
      };
    });
    return {
      schemaVersion: 1,
      name: String(candidate.name || "Meu dataset").trim() || "Meu dataset",
      resolution: resolution,
      classes: { "-1": negativeClass, "1": positiveClass },
      samples: samples
    };
  }

  function loadProject() {
    try {
      var saved = window.localStorage.getItem(STORAGE_KEY);
      return saved ? normalizeProject(JSON.parse(saved)) : defaultProject();
    } catch (error) {
      return defaultProject();
    }
  }

  var project = loadProject();
  var pixels = blankPixels(project.resolution);
  var selectedLabel = -1;
  var selectedSplit = "train";
  var activeTool = "draw";
  var editingId = null;
  var drawing = false;
  var drawingValue = 1;

  // Persistência e mensagens da interface.
  function saveLocal() {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(project));
  }

  function notify(message, isError) {
    window.clearTimeout(statusTimer);
    elements.statusMessage.textContent = message;
    elements.statusMessage.classList.toggle("error", Boolean(isError));
    elements.statusMessage.hidden = false;
    statusTimer = window.setTimeout(function () {
      elements.statusMessage.hidden = true;
    }, 3200);
  }

  function nextEntryName() {
    return "Entrada " + (project.samples.length + 1);
  }

  function syncDatasetFields() {
    elements.datasetName.value = project.name;
    elements.negativeClass.value = project.classes["-1"];
    elements.positiveClass.value = project.classes["1"];
    elements.resolution.value = String(project.resolution);
    updateClassNames();
  }

  function updateClassNames() {
    var negativeName = project.classes["-1"] || "Categoria −1";
    var positiveName = project.classes["1"] || "Categoria +1";
    elements.negativeCountName.textContent = negativeName;
    elements.positiveCountName.textContent = positiveName;
    elements.negativeChoiceName.textContent = negativeName;
    elements.positiveChoiceName.textContent = positiveName;
  }

  function countSamples(label, split) {
    return project.samples.filter(function (sample) {
      return sample.label === label && sample.split === split;
    }).length;
  }

  function renderCounts() {
    elements.negativeTrainCount.textContent = String(countSamples(-1, "train"));
    elements.negativeTestCount.textContent = String(countSamples(-1, "test"));
    elements.positiveTrainCount.textContent = String(countSamples(1, "train"));
    elements.positiveTestCount.textContent = String(countSamples(1, "test"));
  }

  // Reconstrói a matriz interativa sempre que a resolução ou a imagem muda.
  function renderGrid() {
    elements.pixelGrid.innerHTML = "";
    elements.pixelGrid.style.setProperty("--resolution", String(project.resolution));
    pixels.forEach(function (pixel, index) {
      var row = Math.floor(index / project.resolution) + 1;
      var column = (index % project.resolution) + 1;
      var cell = document.createElement("button");
      cell.type = "button";
      cell.className = "pixel-cell" + (pixel === 1 ? " filled" : "");
      cell.dataset.index = String(index);
      cell.setAttribute("role", "gridcell");
      cell.setAttribute("aria-label", "Linha " + row + ", coluna " + column);
      cell.setAttribute("aria-pressed", pixel === 1 ? "true" : "false");
      cell.addEventListener("pointerdown", function (event) {
        event.preventDefault();
        drawing = true;
        drawingValue = activeTool === "draw" ? 1 : -1;
        paintCell(index, drawingValue);
      });
      cell.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          paintCell(index, activeTool === "draw" ? 1 : -1);
        }
      });
      elements.pixelGrid.appendChild(cell);
    });
  }

  function paintCell(index, value) {
    if (index < 0 || index >= pixels.length || pixels[index] === value) return;
    pixels[index] = value;
    var cell = elements.pixelGrid.querySelector('[data-index="' + index + '"]');
    if (cell) {
      cell.classList.toggle("filled", value === 1);
      cell.setAttribute("aria-pressed", value === 1 ? "true" : "false");
    }
  }

  function setTool(tool) {
    activeTool = tool;
    var drawingActive = tool === "draw";
    elements.drawTool.classList.toggle("active", drawingActive);
    elements.eraseTool.classList.toggle("active", !drawingActive);
    elements.drawTool.setAttribute("aria-pressed", drawingActive ? "true" : "false");
    elements.eraseTool.setAttribute("aria-pressed", drawingActive ? "false" : "true");
  }

  function setSplit(split) {
    selectedSplit = split;
    elements.splitSelector.querySelectorAll("button").forEach(function (button) {
      var active = button.dataset.split === split;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function setLabel(label) {
    selectedLabel = label;
    elements.categorySelector.querySelectorAll("button").forEach(function (button) {
      var active = Number(button.dataset.label) === label;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  // A categoria e o conjunto permanecem selecionados ao criar a próxima entrada.
  function prepareNewEntry() {
    editingId = null;
    pixels = blankPixels(project.resolution);
    elements.entryName.value = nextEntryName();
    elements.saveEntryButton.textContent = "Adicionar entrada";
    elements.cancelEditButton.hidden = true;
    renderGrid();
  }

  function editEntry(id) {
    var sample = project.samples.find(function (item) { return item.id === id; });
    if (!sample) return;
    editingId = sample.id;
    pixels = sample.pixels.slice();
    elements.entryName.value = sample.name;
    setLabel(sample.label);
    setSplit(sample.split);
    elements.saveEntryButton.textContent = "Salvar alterações";
    elements.cancelEditButton.hidden = false;
    renderGrid();
    elements.entryName.focus();
    window.scrollTo({ top: elements.editorPanel ? Math.max(0, elements.editorPanel.offsetTop - 16) : 0, behavior: "smooth" });
  }

  function duplicateEntry(id) {
    var index = project.samples.findIndex(function (item) { return item.id === id; });
    if (index < 0) return;
    var source = project.samples[index];
    var copy = {
      id: makeId(),
      name: source.name + " — cópia",
      label: source.label,
      split: source.split,
      pixels: source.pixels.slice()
    };
    project.samples.splice(index + 1, 0, copy);
    saveLocal();
    renderEntries();
    renderCounts();
    notify("Entrada duplicada.");
  }

  function deleteEntry(id) {
    var sample = project.samples.find(function (item) { return item.id === id; });
    if (!sample) return;
    if (!window.confirm('Excluir a entrada "' + sample.name + '"?')) return;
    project.samples = project.samples.filter(function (item) { return item.id !== id; });
    if (editingId === id) prepareNewEntry();
    saveLocal();
    renderEntries();
    renderCounts();
    notify("Entrada excluída.");
  }

  function actionButton(label, className, handler) {
    var button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (className) button.className = className;
    button.addEventListener("click", handler);
    return button;
  }

  // Cria a miniatura bipolar usada no visualizador compacto.
  function createThumbnail(sample) {
    var thumbnail = document.createElement("div");
    thumbnail.className = "entry-thumbnail";
    thumbnail.style.setProperty("--resolution", String(project.resolution));
    thumbnail.setAttribute("aria-hidden", "true");

    sample.pixels.forEach(function (pixel) {
      var point = document.createElement("i");
      point.className = "thumbnail-pixel" + (pixel === 1 ? " filled" : "");
      thumbnail.appendChild(point);
    });
    return thumbnail;
  }

  // Renderiza as entradas lado a lado, sem repetir o editor principal.
  function renderEntries() {
    elements.entryList.innerHTML = "";
    elements.emptyState.hidden = project.samples.length > 0;
    elements.entryList.hidden = project.samples.length === 0;
    elements.entryTotal.textContent = project.samples.length + (project.samples.length === 1 ? " entrada" : " entradas");

    project.samples.forEach(function (sample) {
      var item = document.createElement("article");
      item.className = "entry-item";

      var thumbnail = createThumbnail(sample);

      var nameBlock = document.createElement("div");
      nameBlock.className = "entry-item-name";
      var name = document.createElement("strong");
      name.textContent = sample.name;
      var dimensions = document.createElement("small");
      dimensions.textContent = project.resolution + " × " + project.resolution;
      nameBlock.appendChild(name);
      nameBlock.appendChild(dimensions);

      var label = document.createElement("span");
      label.className = "label-chip " + (sample.label === -1 ? "negative" : "positive");
      label.textContent = (sample.label === -1 ? "−1 · " : "+1 · ") + project.classes[String(sample.label)];

      var split = document.createElement("span");
      split.className = "split-chip";
      split.textContent = sample.split === "train" ? "Treinamento" : "Teste";

      var actions = document.createElement("div");
      actions.className = "entry-actions";
      actions.appendChild(actionButton("Editar", "", function () { editEntry(sample.id); }));
      actions.appendChild(actionButton("Duplicar", "", function () { duplicateEntry(sample.id); }));
      actions.appendChild(actionButton("Excluir", "danger", function () { deleteEntry(sample.id); }));

      var details = document.createElement("div");
      details.className = "entry-item-details";
      details.appendChild(nameBlock);
      details.appendChild(label);
      details.appendChild(split);
      details.appendChild(actions);

      item.appendChild(thumbnail);
      item.appendChild(details);
      elements.entryList.appendChild(item);
    });
  }

  // Inclui uma entrada nova ou substitui a entrada que está sendo editada.
  function saveEntry() {
    var name = elements.entryName.value.trim() || nextEntryName();
    if (editingId) {
      var existing = project.samples.find(function (sample) { return sample.id === editingId; });
      if (!existing) return;
      existing.name = name;
      existing.label = selectedLabel;
      existing.split = selectedSplit;
      existing.pixels = pixels.slice();
      notify("Alterações salvas.");
    } else {
      project.samples.push({
        id: makeId(),
        name: name,
        label: selectedLabel,
        split: selectedSplit,
        pixels: pixels.slice()
      });
      notify("Entrada adicionada.");
    }
    saveLocal();
    renderEntries();
    renderCounts();
    prepareNewEntry();
  }

  // Mantém cada vetor de pixels em uma única linha sem compactar o restante do JSON.
  function stringifyDataset(dataset) {
    var compactArrays = [];
    var text = JSON.stringify(dataset, function (key, value) {
      if (key === "pixels" && Array.isArray(value)) {
        var marker = "__ADALINE_PIXELS_" + compactArrays.length + "__";
        compactArrays.push({ marker: marker, value: value });
        return marker;
      }
      return value;
    }, 2);

    compactArrays.forEach(function (entry) {
      text = text.replace(JSON.stringify(entry.marker), JSON.stringify(entry.value));
    });
    return text;
  }

  function exportDataset() {
    project.name = elements.datasetName.value.trim() || "Meu dataset";
    project.classes["-1"] = elements.negativeClass.value.trim();
    project.classes["1"] = elements.positiveClass.value.trim();
    if (!project.classes["-1"] || !project.classes["1"]) {
      notify("Preencha os nomes das duas categorias.", true);
      return;
    }
    saveLocal();
    var blob = new Blob([stringifyDataset(project)], { type: "application/json" });
    var url = URL.createObjectURL(blob);
    var link = document.createElement("a");
    link.href = url;
    link.download = "dataset.json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 0);
    notify("dataset.json exportado.");
  }

  function importDataset(file) {
    if (!file) return;
    var reader = new FileReader();
    reader.addEventListener("load", function () {
      try {
        project = normalizeProject(JSON.parse(String(reader.result)));
        saveLocal();
        syncDatasetFields();
        renderCounts();
        renderEntries();
        prepareNewEntry();
        notify("Dataset importado.");
      } catch (error) {
        notify(error instanceof Error ? error.message : "Não foi possível importar o arquivo.", true);
      } finally {
        elements.importInput.value = "";
      }
    });
    reader.readAsText(file);
  }

  // Inverte posições distintas da imagem atual de acordo com o percentual escolhido.
  function addNoise() {
    var percentage = Number(elements.noiseAmount.value);
    var amount = Math.max(1, Math.round(pixels.length * percentage / 100));
    var available = Array.from({ length: pixels.length }, function (_, index) { return index; });

    for (var index = available.length - 1; index > 0; index -= 1) {
      var randomIndex = Math.floor(Math.random() * (index + 1));
      var temporary = available[index];
      available[index] = available[randomIndex];
      available[randomIndex] = temporary;
    }

    available.slice(0, amount).forEach(function (pixelIndex) {
      pixels[pixelIndex] *= -1;
    });
    renderGrid();
    notify(amount + " pixels invertidos no desenho atual.");
  }

  // Eventos das configurações do dataset.
  elements.datasetName.addEventListener("input", function () {
    project.name = elements.datasetName.value;
    saveLocal();
  });

  elements.negativeClass.addEventListener("input", function () {
    project.classes["-1"] = elements.negativeClass.value;
    updateClassNames();
    saveLocal();
    renderEntries();
  });

  elements.positiveClass.addEventListener("input", function () {
    project.classes["1"] = elements.positiveClass.value;
    updateClassNames();
    saveLocal();
    renderEntries();
  });

  elements.resolution.addEventListener("change", function () {
    var nextResolution = Number(elements.resolution.value);
    if (nextResolution === project.resolution) return;
    if (project.samples.length > 0 && !window.confirm("Alterar a resolução excluirá todas as entradas salvas. Continuar?")) {
      elements.resolution.value = String(project.resolution);
      return;
    }
    project.resolution = nextResolution;
    project.samples = [];
    saveLocal();
    renderCounts();
    renderEntries();
    prepareNewEntry();
  });

  elements.splitSelector.addEventListener("click", function (event) {
    var button = event.target.closest("button[data-split]");
    if (button) setSplit(button.dataset.split);
  });

  elements.categorySelector.addEventListener("click", function (event) {
    var button = event.target.closest("button[data-label]");
    if (button) setLabel(Number(button.dataset.label));
  });

  // Eventos do desenho, do ruído e do formulário da entrada.
  elements.drawTool.addEventListener("click", function () { setTool("draw"); });
  elements.eraseTool.addEventListener("click", function () { setTool("erase"); });
  elements.clearDrawingButton.addEventListener("click", function () {
    pixels = blankPixels(project.resolution);
    renderGrid();
  });
  elements.noiseAmount.addEventListener("input", function () {
    elements.noiseValue.textContent = elements.noiseAmount.value + "%";
  });
  elements.addNoiseButton.addEventListener("click", addNoise);
  elements.newEntryButton.addEventListener("click", prepareNewEntry);
  elements.cancelEditButton.addEventListener("click", prepareNewEntry);
  elements.saveEntryButton.addEventListener("click", saveEntry);
  elements.importButton.addEventListener("click", function () { elements.importInput.click(); });
  elements.importInput.addEventListener("change", function () { importDataset(elements.importInput.files[0]); });
  elements.exportButton.addEventListener("click", exportDataset);

  // O ponteiro pode continuar o traço mesmo quando cruza várias células rapidamente.
  document.addEventListener("pointermove", function (event) {
    if (!drawing) return;
    var target = document.elementFromPoint(event.clientX, event.clientY);
    var cell = target && target.closest ? target.closest(".pixel-cell") : null;
    if (cell && elements.pixelGrid.contains(cell)) {
      event.preventDefault();
      paintCell(Number(cell.dataset.index), drawingValue);
    }
  }, { passive: false });

  document.addEventListener("pointerup", function () { drawing = false; });
  document.addEventListener("pointercancel", function () { drawing = false; });

  // Estado inicial restaurado do armazenamento local.
  syncDatasetFields();
  setTool(activeTool);
  setSplit(selectedSplit);
  setLabel(selectedLabel);
  renderCounts();
  renderEntries();
  prepareNewEntry();
})();
