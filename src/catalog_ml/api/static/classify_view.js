// Classify view: a product form, a queue that runs one product at a time, and a result for each product.

import { classifyProduct, getActiveTaxonomy } from "./api.js";
import { readStoredValue, storeValue } from "./browser_storage.js";
import { categoryPath, renderCategoryOverview, renderCategoryRoute } from "./category_tree.js";
import { byId, createElement, showMessage } from "./dom.js";
import { SAMPLE_PRODUCTS } from "./sample_products.js";

const SAVED_RESULTS_KEY = "catalog-ml-classifications";
const MAXIMUM_SAVED_RESULTS = 30;

let entries = [];
let categories = [];
let isQueueRunning = false;
let isInitialized = false;

function saveFinishedEntries() {
  storeValue("sessionStorage", SAVED_RESULTS_KEY, entries.filter((entry) => entry.state === "done").slice(0, MAXIMUM_SAVED_RESULTS));
}

// Never round up to 100%, because the model is not certain.
function formatConfidence(confidence) {
  return `${Math.min(99.9, Math.floor(confidence * 1000) / 10)}%`;
}

function addAttributeRow(name = "", value = "") {
  const row = createElement(
    "div",
    { class: "attribute-row" },
    createElement("input", { "aria-label": "Detail name", placeholder: "color", maxlength: 100, value: name }),
    createElement("input", { "aria-label": "Detail value", placeholder: "black", maxlength: 1000, value }),
    createElement("button", { type: "button", class: "quiet", onclick: () => row.remove() }, "Remove"),
  );
  byId("attribute-rows").append(row);
  return row;
}

function fillForm(sample) {
  byId("product-title").value = sample.title;
  byId("product-description").value = sample.description;
  byId("attribute-rows").replaceChildren();
  for (const [name, value] of Object.entries(sample.attributes)) addAttributeRow(name, value);
  showMessage(byId("product-form-error"), null);
}

function readForm() {
  const attributes = {};
  for (const row of byId("attribute-rows").children) {
    const [name, value] = [row.children[0].value.trim(), row.children[1].value.trim()];
    if (name && value) attributes[name] = value;
  }
  return { title: byId("product-title").value.trim(), description: byId("product-description").value.trim(), attributes };
}

function renderWaitingEntry(entry) {
  const isRunning = entry.state === "running";
  return createElement(
    "article",
    { class: `result ${entry.state}` },
    createElement("h2", {}, entry.product.title),
    createElement("p", {}, isRunning ? "Reading the product. " : "Waiting for its turn. ", isRunning && createElement("span", { class: "elapsed", "aria-hidden": "true" })),
    isRunning ? createElement("div", { class: "working", "aria-hidden": "true" }) : createElement("button", { type: "button", class: "quiet", onclick: () => removeEntry(entry) }, "Remove"),
  );
}

function renderFailedEntry(entry) {
  return createElement(
    "article",
    { class: "result failed" },
    createElement("h2", {}, entry.product.title),
    createElement("p", {}, entry.error),
    createElement("button", { type: "button", class: "quiet", onclick: () => retryEntry(entry) }, "Try again"),
  );
}

function describeOutcome(result) {
  if (result.status === "classified") return result.category_path.at(-1);
  if (result.status === "no_matching_category") return "No category fits";
  return "The model gave no usable answer";
}

function renderOtherCandidates(result) {
  const otherNames = result.candidate_category_ids
    .filter((categoryId) => categoryId !== result.category_id)
    .map((categoryId) => categoryPath(categories, categoryId).at(-1)?.name)
    .filter(Boolean);
  if (otherNames.length === 0) return null;
  return createElement("p", { class: "considered" }, createElement("strong", {}, "Also on the shortlist: "), `${otherNames.join(", ")}.`);
}

function renderFinishedEntry(entry) {
  const { product, result } = entry;
  const isFallback = result.status === "fallback";
  return createElement(
    "article",
    { class: "result done" },
    createElement(
      "div",
      { class: "verdict" },
      createElement("p", { class: "product-name" }, product.title),
      createElement("h2", {}, describeOutcome(result)),
      !isFallback && createElement("p", { class: "confidence" }, createElement("span", { class: "confidence-bar", style: `--share:${result.confidence}` }), `${formatConfidence(result.confidence)} confident`),
      createElement("p", {}, result.reason),
      result.prompt_injection_suspected && createElement("p", { class: "warning" }, "This product text may contain instructions aimed at the model. Check the result yourself."),
      renderOtherCandidates(result),
    ),
    renderCategoryRoute(categories, result.category_id),
  );
}

function renderEntry(entry) {
  if (entry.state === "done") return renderFinishedEntry(entry);
  if (entry.state === "failed") return renderFailedEntry(entry);
  return renderWaitingEntry(entry);
}

function renderEntries() {
  byId("classification-results").replaceChildren(...entries.map(renderEntry));
  byId("category-overview").hidden = entries.length > 0;
}

function removeEntry(entry) {
  entries = entries.filter((candidate) => candidate !== entry);
  renderEntries();
}

function retryEntry(entry) {
  entry.state = "waiting";
  renderEntries();
  runQueue();
}

function startElapsedTimer() {
  const startedAt = performance.now();
  const update = () => {
    const elapsedLabel = document.querySelector(".result.running .elapsed");
    if (elapsedLabel) elapsedLabel.textContent = `${Math.round((performance.now() - startedAt) / 1000)} s so far. A local model on a CPU takes 10 to 20 s.`;
  };
  update();
  return setInterval(update, 1000);
}

async function runEntry(entry) {
  entry.state = "running";
  renderEntries();
  const timer = startElapsedTimer();
  try {
    entry.result = await classifyProduct(entry.product);
    entry.state = "done";
    await loadCategories();
  } catch (error) {
    entry.state = "failed";
    entry.error = error.message;
  }
  clearInterval(timer);
  saveFinishedEntries();
  renderEntries();
}

// The local model answers one product at a time, so results appear as soon as each is ready.
async function runQueue() {
  if (isQueueRunning) return;
  isQueueRunning = true;
  let nextEntry = entries.findLast((entry) => entry.state === "waiting");
  while (nextEntry) {
    await runEntry(nextEntry);
    nextEntry = entries.findLast((entry) => entry.state === "waiting");
  }
  isQueueRunning = false;
}

function queueProducts(products) {
  for (const product of products) {
    const productId = `web-${crypto.getRandomValues(new Uint32Array(1))[0].toString(36)}`;
    entries.unshift({ product: { product_id: productId, title: product.title, description: product.description, attributes: product.attributes }, state: "waiting" });
  }
  renderEntries();
  byId("classification-results").scrollIntoView({ block: "start" });
  runQueue();
}

function submitForm(event) {
  event.preventDefault();
  const product = readForm();
  if (!product.title) {
    showMessage(byId("product-form-error"), "Enter a product title first.");
    byId("product-title").focus();
    return;
  }
  showMessage(byId("product-form-error"), null);
  queueProducts([product]);
}

async function loadCategories() {
  categories = (await getActiveTaxonomy()).categories;
}

async function showCategoryOverview() {
  const overview = byId("category-overview");
  try {
    await loadCategories();
    overview.replaceChildren(createElement("h2", {}, `The ${categories.length} categories it can choose from`), renderCategoryOverview(categories));
  } catch (error) {
    overview.replaceChildren(createElement("p", { class: "notice" }, error.message));
  }
  renderEntries();
}

function initialize() {
  const sampleButtons = SAMPLE_PRODUCTS.map((sample) => createElement("button", { type: "button", onclick: () => fillForm(sample) }, sample.label));
  byId("sample-products").append(...sampleButtons, createElement("button", { type: "button", class: "strong", onclick: () => queueProducts(SAMPLE_PRODUCTS) }, `Classify all ${SAMPLE_PRODUCTS.length}`));
  byId("add-attribute").addEventListener("click", () => addAttributeRow().children[0].focus());
  byId("product-form").addEventListener("submit", submitForm);
  fillForm(SAMPLE_PRODUCTS[0]);
  entries = readStoredValue("sessionStorage", SAVED_RESULTS_KEY, []);
  isInitialized = true;
}

export function openClassifyView() {
  if (!isInitialized) initialize();
  showCategoryOverview();
}
