"use strict";

const form = document.querySelector("#analysis-form");
const algorithmSelect = document.querySelector("#algorithm");
const fileInput = document.querySelector("#dataset-file");
const fileNameLabel = document.querySelector("#file-name");
const runButton = document.querySelector("#run-button");
const errorMessage = document.querySelector("#error-message");
const loadingMessage = document.querySelector("#loading-message");
const downloadButton = document.querySelector("#download-button");

const palette = ["#16877d", "#e79a50", "#7387cf", "#ca6f84", "#73a653", "#9d75c4", "#d0b040", "#4a9ca9"];
let latestResult = null;

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  errorMessage.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function clearError() {
  errorMessage.textContent = "";
  errorMessage.hidden = true;
}

function setLoading(isLoading) {
  loadingMessage.hidden = !isLoading;
  runButton.disabled = isLoading;
  runButton.querySelector(".button-label").textContent = isLoading ? "Analyzing…" : "Run segmentation";
}

function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function createTable(headers, rows, options = {}) {
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = options.emptyMessage || "No rows to display.";
    return empty;
  }
  const table = document.createElement("table");
  const head = document.createElement("thead");
  const headerRow = document.createElement("tr");
  headers.forEach((header) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = header;
    headerRow.append(cell);
  });
  head.append(headerRow);
  table.append(head);

  const body = document.createElement("tbody");
  rows.forEach((row) => {
    const tableRow = document.createElement("tr");
    row.forEach((value, index) => {
      const cell = document.createElement("td");
      if (options.segmentColumn === index) {
        const chip = document.createElement("span");
        chip.className = "segment-chip";
        chip.textContent = value === null || value === undefined ? "—" : String(value);
        cell.append(chip);
      } else {
        cell.textContent = value === null || value === undefined ? "—" : String(value);
      }
      tableRow.append(cell);
    });
    body.append(tableRow);
  });
  table.append(body);
  return table;
}

function replaceContents(selector, node) {
  const container = document.querySelector(selector);
  container.replaceChildren(node);
}

function renderDataset(dataset) {
  document.querySelector("#dataset-shape").textContent =
    `${dataset.row_count.toLocaleString()} rows · ${dataset.column_count} columns`;

  const columnRows = dataset.columns.map((column) => [
    column.name,
    column.type,
    column.missing.toLocaleString(),
    column.unique.toLocaleString(),
  ]);
  replaceContents("#column-table", createTable(
    ["Column", "Type", "Missing", "Unique"],
    columnRows,
  ));

  const statisticNames = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "unique", "top", "frequency"];
  const statisticRows = dataset.statistics.map((entry) => [
    entry.column,
    ...statisticNames.map((name) => {
      const value = entry[name];
      return typeof value === "number" ? formatNumber(value, name === "count" || name === "unique" || name === "frequency" ? 0 : 2) : value ?? "—";
    }),
  ]);
  replaceContents("#statistics-table", createTable(
    ["Column", ...statisticNames],
    statisticRows,
  ));

  const previewColumns = dataset.columns.map((column) => column.name);
  const previewRows = dataset.preview.map((record) => previewColumns.map((column) => record[column]));
  replaceContents("#preview-table", createTable(previewColumns, previewRows));
}

function renderDistribution(items) {
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "The selected algorithm did not assign any customers to a segment.";
    replaceContents("#cluster-distribution", empty);
    return;
  }
  const total = items.reduce((sum, item) => sum + item.customer_count, 0) || 1;
  const maxCount = Math.max(...items.map((item) => item.customer_count), 1);
  const list = document.createElement("div");
  list.className = "distribution-list";
  items.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "distribution-item";
    const name = document.createElement("span");
    name.className = "distribution-name";
    name.textContent = item.segment;
    const value = document.createElement("span");
    value.className = "distribution-value";
    value.textContent = `${item.customer_count.toLocaleString()} · ${Math.round(item.customer_count / total * 100)}%`;
    const track = document.createElement("div");
    track.className = "distribution-track";
    const fill = document.createElement("div");
    fill.className = "distribution-fill";
    fill.style.width = `${item.customer_count / maxCount * 100}%`;
    fill.style.backgroundColor = item.cluster === -1 ? "#9aa7ad" : palette[index % palette.length];
    track.append(fill);
    row.append(name, value, track);
    list.append(row);
  });
  replaceContents("#cluster-distribution", list);
}

function renderScatter(chart) {
  const container = document.querySelector("#scatter-chart");
  if (!chart.points.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No customer points are available.";
    container.replaceChildren(empty);
    return;
  }

  const width = 760;
  const height = 330;
  const margin = { top: 20, right: 18, bottom: 54, left: 62 };
  const xValues = chart.points.map((point) => point.x);
  const yValues = chart.points.map((point) => point.y);
  const xMin = Math.min(...xValues);
  const xMax = Math.max(...xValues);
  const yMin = Math.min(...yValues);
  const yMax = Math.max(...yValues);
  const xRange = xMax - xMin || 1;
  const yRange = yMax - yMin || 1;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Customer scatter chart: ${chart.x_feature} by ${chart.y_feature}`);

  function addSvgElement(tag, attributes = {}, text = "") {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
    if (text) element.textContent = text;
    svg.append(element);
    return element;
  }

  for (let index = 0; index < 5; index += 1) {
    const fraction = index / 4;
    const y = margin.top + fraction * plotHeight;
    const x = margin.left + fraction * plotWidth;
    addSvgElement("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "chart-grid" });
    addSvgElement("line", { x1: x, y1: margin.top, x2: x, y2: height - margin.bottom, class: "chart-grid" });
    addSvgElement("text", { x: margin.left - 10, y: y + 3, "text-anchor": "end", class: "chart-axis" }, formatNumber(yMax - fraction * yRange, 0));
    addSvgElement("text", { x, y: height - margin.bottom + 18, "text-anchor": "middle", class: "chart-axis" }, formatNumber(xMin + fraction * xRange, 0));
  }
  addSvgElement("text", { x: margin.left + plotWidth / 2, y: height - 7, "text-anchor": "middle", class: "chart-axis-title" }, chart.x_feature);
  const yTitle = addSvgElement("text", { x: 14, y: margin.top + plotHeight / 2, "text-anchor": "middle", class: "chart-axis-title" }, chart.y_feature);
  yTitle.setAttribute("transform", `rotate(-90 14 ${margin.top + plotHeight / 2})`);

  const clusters = [...new Set(chart.points.map((point) => point.cluster))].sort((a, b) => a - b);
  const colorByCluster = new Map(clusters.map((cluster, index) => [
    cluster,
    cluster === -1 ? "#9aa7ad" : palette[index % palette.length],
  ]));
  chart.points.forEach((point) => {
    const circle = addSvgElement("circle", {
      cx: margin.left + ((point.x - xMin) / xRange) * plotWidth,
      cy: margin.top + ((yMax - point.y) / yRange) * plotHeight,
      r: 4.2,
      fill: colorByCluster.get(point.cluster),
      class: "chart-point",
    });
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = `Customer ${point.customer_id} · ${point.segment} · ${chart.x_feature}: ${point.x} · ${chart.y_feature}: ${point.y}`;
    circle.append(title);
  });
  clusters.forEach((cluster, index) => {
    const legendX = margin.left + index * 138;
    const legendY = height - margin.bottom + 40;
    addSvgElement("circle", { cx: legendX, cy: legendY - 3, r: 4, fill: colorByCluster.get(cluster) });
    addSvgElement("text", {
      x: legendX + 9,
      y: legendY,
      class: "chart-legend",
    }, cluster === -1 ? "Noise" : `Cluster ${cluster}`);
  });
  container.replaceChildren(svg);
}

function renderProfiles(profiles) {
  const columns = [...new Set(profiles.flatMap((profile) => Object.keys(profile)))];
  const rows = profiles.map((profile) => columns.map((column) => {
    const value = profile[column];
    return typeof value === "number" && column !== "cluster" && column !== "customer_count"
      ? formatNumber(value, 2)
      : value;
  }));
  replaceContents("#profile-table", createTable(columns, rows, {
    segmentColumn: columns.indexOf("segment"),
  }));
}

function renderCustomers(rows) {
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No customer assignments were returned.";
    replaceContents("#customer-table", empty);
    return;
  }
  const columns = Object.keys(rows[0]);
  const visibleRows = rows.slice(0, 250).map((record) => columns.map((column) => record[column]));
  const table = createTable(columns, visibleRows, {
    segmentColumn: columns.indexOf("Segment"),
  });
  if (rows.length > visibleRows.length) {
    const note = document.createElement("p");
    note.className = "table-note";
    note.textContent = `Showing the first ${visibleRows.length.toLocaleString()} of ${rows.length.toLocaleString()} rows. Download the CSV for all results.`;
    replaceContents("#customer-table", table);
    document.querySelector("#customer-table").append(note);
  } else {
    replaceContents("#customer-table", table);
  }
  document.querySelector("#customer-table-count").textContent =
    `${rows.length.toLocaleString()} customers`;
}

function renderResult(result) {
  latestResult = result;
  document.querySelector("#customer-count").textContent = result.row_count.toLocaleString();
  document.querySelector("#cluster-count").textContent = result.cluster_count.toLocaleString();
  document.querySelector("#average-income").textContent = formatNumber(result.average_income);
  document.querySelector("#average-spending").textContent = formatNumber(result.average_spending);
  document.querySelector("#source-label").textContent = result.source_name;
  document.querySelector("#algorithm-label").textContent =
    `${result.algorithm_name} · ${result.features.length} features`;
  document.querySelector("#result-algorithm").textContent = result.algorithm_name;
  document.querySelector("#silhouette-score").textContent = formatNumber(result.evaluation.silhouette, 3);
  document.querySelector("#davies-score").textContent = formatNumber(result.evaluation.davies_bouldin, 3);
  document.querySelector("#calinski-score").textContent = formatNumber(result.evaluation.calinski_harabasz, 1);
  document.querySelector("#noise-count").textContent = result.evaluation.noise_count.toLocaleString();
  document.querySelector("#customer-table-count").textContent =
    `${result.rows.length.toLocaleString()} customers`;

  renderDataset(result.dataset);
  renderDistribution(result.cluster_sizes);
  renderScatter(result.scatter);
  renderProfiles(result.profiles);
  renderCustomers(result.rows);
  downloadButton.disabled = result.rows.length === 0;
}

function updateParameterFields() {
  const selectedAlgorithm = algorithmSelect.value;
  document.querySelectorAll(".parameter-group").forEach((group) => {
    const algorithms = group.dataset.algorithms.split(",");
    const isVisible = algorithms.includes(selectedAlgorithm);
    group.hidden = !isVisible;
    group.querySelectorAll("input, select").forEach((control) => {
      control.disabled = !isVisible;
    });
  });
}

async function analyze(event) {
  event.preventDefault();
  clearError();
  setLoading(true);
  try {
    const formData = new FormData(form);
    if (!fileInput.files.length) formData.delete("file");
    const response = await fetch("/api/analyze", { method: "POST", body: formData });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "The analysis could not be completed.");
    renderResult(payload);
  } catch (error) {
    showError(error instanceof Error ? error.message : "The analysis could not be completed.");
  } finally {
    setLoading(false);
  }
}

function exportCsv() {
  if (!latestResult || !latestResult.rows.length) return;
  const columns = Object.keys(latestResult.rows[0]);
  const escapeValue = (value) => {
    let text = value === null || value === undefined ? "" : String(value);
    if (typeof value === "string" && /^[\s]*[=+\-@]/.test(text)) text = `'${text}`;
    return `"${text.replaceAll('"', '""')}"`;
  };
  const csv = [
    columns.map(escapeValue).join(","),
    ...latestResult.rows.map((row) => columns.map((column) => escapeValue(row[column])).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `segmented_${latestResult.source_name.replace(/\.csv$/i, "")}.csv`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

algorithmSelect.addEventListener("change", updateParameterFields);
fileInput.addEventListener("change", () => {
  fileNameLabel.textContent = fileInput.files.length ? fileInput.files[0].name : "Mall Customers sample";
});
document.querySelector("#sample-button").addEventListener("click", () => {
  fileInput.value = "";
  fileNameLabel.textContent = "Mall Customers sample";
  form.requestSubmit();
});
form.addEventListener("submit", analyze);
downloadButton.addEventListener("click", exportCsv);

updateParameterFields();
form.requestSubmit();
