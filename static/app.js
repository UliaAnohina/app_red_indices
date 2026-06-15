const state = {
  images: [],
  currentIndex: 0,
  pendingInputReason: "initial",
};

const refs = {
  uploadScreen: document.getElementById("uploadScreen"),
  resultsScreen: document.getElementById("resultsScreen"),
  initialDropzone: document.getElementById("initialDropzone"),
  fileInput: document.getElementById("fileInput"),
  imageFrame: document.getElementById("imageFrame"),
  mainImage: document.getElementById("mainImage"),
  filename: document.getElementById("filename"),
  removeButton: document.getElementById("removeButton"),
  prevButton: document.getElementById("prevButton"),
  nextButton: document.getElementById("nextButton"),
  actions: document.querySelector(".actions"),
  csvButton: document.getElementById("csvButton"),
  maskButton: document.getElementById("maskButton"),
  addButton: document.getElementById("addButton"),
  allCsvButton: document.getElementById("allCsvButton"),
  chromaValue: document.getElementById("chromaValue"),
  cirgValue: document.getElementById("cirgValue"),
  bValue: document.getElementById("bValue"),
  status: document.getElementById("status"),
};

const INDEX_ORDER = window.INDEX_ORDER || [];

refs.initialDropzone.addEventListener("click", () => openFileDialog("initial"));
refs.addButton.addEventListener("click", () => openFileDialog("add"));
refs.fileInput.addEventListener("change", () => {
  const files = Array.from(refs.fileInput.files || []);
  refs.fileInput.value = "";
  handleFiles(files);
});

refs.prevButton.addEventListener("click", () => moveCurrent(-1));
refs.nextButton.addEventListener("click", () => moveCurrent(1));
refs.removeButton.addEventListener("click", excludeCurrentImage);
refs.csvButton.addEventListener("click", () => {
  const image = getCurrentImage();
  if (image) {
    downloadCsv([image], `${safeFilename(image.name)}.csv`);
  }
});
refs.allCsvButton.addEventListener("click", () => {
  downloadCsv(getActiveImages(), "all_indices.csv");
});

refs.maskButton.addEventListener("pointerdown", showMask);
refs.maskButton.addEventListener("pointerup", hideMask);
refs.maskButton.addEventListener("pointercancel", hideMask);
refs.maskButton.addEventListener("pointerleave", hideMask);
refs.maskButton.addEventListener("contextmenu", (event) => event.preventDefault());

installDropzone(refs.initialDropzone);
installDropzone(refs.imageFrame);

function openFileDialog(reason) {
  state.pendingInputReason = reason;
  refs.fileInput.click();
}

async function handleFiles(files) {
  if (!files.length) {
    return;
  }

  setStatus("Идет обработка изображений...");
  const formData = new FormData();
  files.forEach((file) => formData.append("images", file));

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();

    if (Array.isArray(payload.images) && payload.images.length > 0) {
      const newImages = payload.images.map((image) => ({
        ...image,
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        excluded: false,
      }));
      state.images.push(...newImages);
      state.currentIndex = getActiveImages().length - newImages.length;
      render();
    }

    const errors = Array.isArray(payload.errors) ? payload.errors : [];
    if (errors.length > 0) {
      setStatus(errors.join("; "));
    } else {
      setStatus("");
    }

    if (!response.ok && !payload.images?.length) {
      setStatus(errors.join("; ") || "Не удалось обработать файлы");
    }
  } catch (error) {
    setStatus(`Не удалось обработать файлы: ${error.message}`);
  }
}

function installDropzone(element) {
  let dragDepth = 0;

  ["dragenter", "dragover"].forEach((eventName) => {
    element.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (eventName === "dragenter") {
        dragDepth += 1;
      }
      element.classList.add("is-dragover");
    });
  });

  element.addEventListener("dragleave", (event) => {
    event.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      element.classList.remove("is-dragover");
    }
  });

  element.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    element.classList.remove("is-dragover");
    const files = Array.from(event.dataTransfer.files || []);
    handleFiles(files);
  });
}

function render() {
  const activeImages = getActiveImages();
  if (activeImages.length === 0) {
    refs.resultsScreen.classList.add("is-hidden");
    refs.uploadScreen.classList.remove("is-hidden");
    state.currentIndex = 0;
    return;
  }

  refs.uploadScreen.classList.add("is-hidden");
  refs.resultsScreen.classList.remove("is-hidden");

  if (state.currentIndex < 0) {
    state.currentIndex = 0;
  }
  if (state.currentIndex >= activeImages.length) {
    state.currentIndex = activeImages.length - 1;
  }

  const image = activeImages[state.currentIndex];
  const filenameLabel = `${state.currentIndex + 1} из ${
    activeImages.length
  }: ${image.name}`;
  refs.filename.textContent = filenameLabel;
  refs.filename.title = filenameLabel;
  refs.mainImage.src = image.imageDataUrl;
  refs.mainImage.dataset.originalSrc = image.imageDataUrl;
  refs.mainImage.dataset.maskSrc = image.maskDataUrl;
  refs.chromaValue.textContent = formatMetric(image.primary.chroma);
  refs.cirgValue.textContent = formatMetric(image.primary.cirg);
  refs.bValue.textContent = formatMetric(image.primary.b);

  const hasMultipleImages = activeImages.length > 1;
  refs.prevButton.classList.toggle("is-invisible", !hasMultipleImages);
  refs.nextButton.classList.toggle("is-invisible", !hasMultipleImages);
  refs.prevButton.disabled = !hasMultipleImages;
  refs.nextButton.disabled = !hasMultipleImages;
  refs.actions.classList.toggle("has-all-csv", hasMultipleImages);
  refs.allCsvButton.classList.toggle("is-hidden", !hasMultipleImages);
}

function getActiveImages() {
  return state.images.filter((image) => !image.excluded);
}

function getCurrentImage() {
  return getActiveImages()[state.currentIndex] || null;
}

function moveCurrent(step) {
  const activeImages = getActiveImages();
  if (activeImages.length <= 1) {
    return;
  }
  state.currentIndex =
    (state.currentIndex + step + activeImages.length) % activeImages.length;
  render();
}

function excludeCurrentImage() {
  const image = getCurrentImage();
  if (!image) {
    return;
  }
  image.excluded = true;
  render();
}

function showMask(event) {
  event.preventDefault();
  const maskSrc = refs.mainImage.dataset.maskSrc;
  if (maskSrc) {
    refs.mainImage.src = maskSrc;
  }
}

function hideMask() {
  const originalSrc = refs.mainImage.dataset.originalSrc;
  if (originalSrc) {
    refs.mainImage.src = originalSrc;
  }
}

function formatMetric(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return Number(value).toLocaleString("ru-RU", {
    minimumFractionDigits: 3,
    maximumFractionDigits: 3,
  });
}

function downloadCsv(images, filename) {
  if (!images.length) {
    setStatus("Нет изображений для CSV");
    return;
  }

  const headers = ["name", "statistic", ...INDEX_ORDER];
  const rows = [headers];
  images.forEach((image) => {
    rows.push(metricRow(image, "mean", image.indicesMean));
    rows.push(metricRow(image, "median", image.indicesMedian));
  });

  const csv = rows.map((row) => row.map(csvCell).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function metricRow(image, statistic, metrics) {
  return [
    image.name,
    statistic,
    ...INDEX_ORDER.map((key) => formatCsvNumber(metrics?.[key])),
  ];
}

function formatCsvNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "";
  }
  return Number(value).toFixed(8);
}

function csvCell(value) {
  const text = String(value ?? "");
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function safeFilename(filename) {
  return filename
    .replace(/[\\/:*?"<>|]+/g, "_")
    .replace(/\s+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 120) || "indices";
}

function setStatus(message) {
  refs.status.textContent = message;
}
