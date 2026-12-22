// Taxonomy view: the category tree, proposed changes waiting for review, and the version history.

import { applyChangeSet, createProposals, discardChangeSet, getActiveTaxonomy, getChangeLog, getChangeSets, getTaxonomyVersion, getTaxonomyVersions, reviewProposal, rollBackTaxonomy } from "./api.js";
import { readStoredValue, storeValue } from "./browser_storage.js";
import { renderCategoryOverview } from "./category_tree.js";
import { askForConfirmation, byId, createElement, showMessage } from "./dom.js";

const REVIEWER_NAME_KEY = "catalog-ml-reviewer";
const REVIEWER_NAME_PATTERN = /^[A-Za-z0-9_.@ -]{1,80}$/;
const OPERATION_LABELS = { add: "Add a category", merge: "Merge categories", split: "Split a category", rename: "Rename a category", update_description: "Rewrite a description" };
const EVENT_LABELS = { created: "Created", applied_change_set: "Changes applied", rolled_back: "Rolled back" };

const categoryNames = new Map();
let isBusy = false;
let isInitialized = false;

const nameOf = (categoryId) => categoryNames.get(categoryId) ?? categoryId;
const formatDate = (timestamp) => new Date(timestamp).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const countOf = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;

function readReviewerName() {
  const input = byId("reviewer-name");
  const reviewer = input.value.trim();
  if (REVIEWER_NAME_PATTERN.test(reviewer)) return reviewer;
  showMessage(byId("taxonomy-error"), "Enter your name at the top first, using letters, numbers, spaces and . _ @ -");
  input.focus();
  return null;
}

// Run one change at a time and always show the server's own explanation when it refuses.
async function runChange(action) {
  if (isBusy) return;
  isBusy = true;
  document.body.classList.add("busy");
  showMessage(byId("taxonomy-error"), null);
  try {
    await action();
  } catch (error) {
    showMessage(byId("taxonomy-error"), error.message);
    byId("taxonomy-error").scrollIntoView({ block: "center" });
  }
  isBusy = false;
  document.body.classList.remove("busy");
  await refreshTaxonomyView();
}

function describeOperation(operation) {
  if (operation.operation === "add") return `${operation.new_category.name}, ${operation.parent_id ? `under ${nameOf(operation.parent_id)}` : "as a new top-level category"}`;
  if (operation.operation === "merge") return `${operation.source_category_ids.map(nameOf).join(", ")} into ${nameOf(operation.target_category_id)}`;
  if (operation.operation === "split") return `${nameOf(operation.category_id)} into ${operation.new_child_categories.map((child) => child.name).join(", ")}`;
  if (operation.operation === "rename") return `${nameOf(operation.category_id)} to ${operation.new_name}`;
  return `${nameOf(operation.category_id)}: ${operation.new_description}`;
}

async function decide(changeSet, proposal, approve) {
  const reviewer = readReviewerName();
  if (reviewer) await runChange(() => reviewProposal(changeSet.change_set_id, proposal.proposal_id, approve, reviewer));
}

function renderDecisionButtons(changeSet, proposal) {
  const buttonFor = (approve, label) => {
    const isChosen = proposal.review_status === (approve ? "approved" : "rejected");
    return createElement("button", { type: "button", class: isChosen ? "decision chosen" : "decision", "aria-pressed": String(isChosen), onclick: () => decide(changeSet, proposal, approve) }, label);
  };
  return createElement("div", { class: "actions" }, buttonFor(true, "Approve"), buttonFor(false, "Reject"));
}

function renderProposal(changeSet, proposal) {
  const { evidence } = proposal;
  const isOpen = changeSet.status === "pending_review";
  return createElement(
    "article",
    { class: `proposal ${proposal.review_status}` },
    createElement("h3", {}, OPERATION_LABELS[proposal.operation.operation]),
    createElement("p", { class: "change" }, describeOperation(proposal.operation)),
    proposal.operation.operation === "add" && createElement("p", {}, `Description: ${proposal.operation.new_category.description}`),
    createElement("p", {}, proposal.rationale),
    createElement("p", { class: "evidence" }, evidence.product_count > 0 ? `Based on ${countOf(evidence.product_count, "product")}, such as ${evidence.example_product_titles.slice(0, 3).join("; ")}.` : evidence.summary),
    proposal.judge_score !== null && createElement("p", { class: "evidence" }, `Model's own check: ${proposal.judge_score.toFixed(1)} of 1`),
    isOpen ? renderDecisionButtons(changeSet, proposal) : createElement("p", { class: "outcome" }, proposal.reviewer ? `${proposal.review_status} by ${proposal.reviewer}` : "Not reviewed"),
  );
}

async function confirmApply(changeSet) {
  const reviewer = readReviewerName();
  if (!reviewer) return;
  const approvedCount = changeSet.proposals.filter((proposal) => proposal.review_status === "approved").length;
  const confirmation = await askForConfirmation({
    title: `Apply ${countOf(approvedCount, "change")}?`,
    text: "This creates a new version of the category tree for everyone and classifies the affected products again, which can take several minutes. You can roll back later.",
    buttonLabel: "Apply changes",
  });
  if (confirmation) await runChange(() => applyChangeSet(changeSet.change_set_id, reviewer));
}

async function confirmDiscard(changeSet) {
  const reviewer = readReviewerName();
  if (!reviewer) return;
  const confirmation = await askForConfirmation({ title: "Discard these proposals?", text: "They are closed without changing the category tree. This cannot be undone.", buttonLabel: "Discard proposals" });
  if (confirmation) await runChange(() => discardChangeSet(changeSet.change_set_id, reviewer));
}

function renderPendingChangeSet(changeSet) {
  const undecidedCount = changeSet.proposals.filter((proposal) => proposal.review_status === "pending").length;
  const hasApproval = changeSet.proposals.some((proposal) => proposal.review_status === "approved");
  return createElement(
    "section",
    { class: "change-set" },
    createElement("h2", {}, "Proposed changes to review"),
    createElement("p", {}, undecidedCount > 0 ? `${countOf(undecidedCount, "proposal")} still to decide, for version ${changeSet.base_version_number}.` : `Every proposal is decided, for version ${changeSet.base_version_number}.`),
    createElement("div", { class: "proposals" }, changeSet.proposals.map((proposal) => renderProposal(changeSet, proposal))),
    createElement(
      "div",
      { class: "actions" },
      createElement("button", { type: "button", class: "primary", disabled: undecidedCount > 0 || !hasApproval, onclick: () => confirmApply(changeSet) }, "Apply approved changes"),
      createElement("button", { type: "button", class: "quiet", onclick: () => confirmDiscard(changeSet) }, "Discard all"),
    ),
  );
}

function renderClosedChangeSet(changeSet) {
  const outcome = changeSet.status === "applied" ? `Applied as version ${changeSet.applied_version_number}` : "Discarded";
  return createElement(
    "details",
    { class: "change-set closed" },
    createElement("summary", {}, `${outcome}, ${formatDate(changeSet.created_at)}, ${countOf(changeSet.proposals.length, "proposal")}`),
    createElement("div", { class: "proposals" }, changeSet.proposals.map((proposal) => renderProposal(changeSet, proposal))),
  );
}

function renderChangeSets(changeSets) {
  const pendingChangeSets = changeSets.filter((changeSet) => changeSet.status === "pending_review");
  const closedChangeSets = changeSets.filter((changeSet) => changeSet.status !== "pending_review").reverse();
  byId("change-sets").replaceChildren(
    ...pendingChangeSets.map(renderPendingChangeSet),
    ...(closedChangeSets.length > 0 ? [createElement("h2", {}, "Past reviews"), ...closedChangeSets.map(renderClosedChangeSet)] : []),
  );
}

async function confirmRollback(versionNumber) {
  const reviewer = readReviewerName();
  if (!reviewer) return;
  const confirmation = await askForConfirmation({ title: `Go back to version ${versionNumber}?`, text: "New products are classified with this version right away. No version is deleted.", buttonLabel: `Use version ${versionNumber}`, needsReason: true });
  if (confirmation) await runChange(() => rollBackTaxonomy(versionNumber, reviewer, confirmation.reason));
}

function renderVersionHistory(changeLog, versionNumbers, activeVersionNumber) {
  const entries = changeLog.toReversed().map((entry) =>
    createElement(
      "li",
      {},
      createElement("h3", {}, `${EVENT_LABELS[entry.event]}: version ${entry.active_version_number}`),
      createElement("p", {}, `${formatDate(entry.timestamp)}, by ${entry.actor}`),
      createElement("p", {}, entry.operation_summaries.length > 0 ? `${entry.operation_summaries.join(". ")}.` : entry.summary),
    ),
  );
  const rollbackButtons = versionNumbers
    .filter((versionNumber) => versionNumber !== activeVersionNumber)
    .map((versionNumber) => createElement("button", { type: "button", class: "quiet", onclick: () => confirmRollback(versionNumber) }, `Switch to version ${versionNumber}`));
  if (rollbackButtons.length > 0) entries.unshift(createElement("li", {}, createElement("div", { class: "actions" }, rollbackButtons)));
  byId("version-history").replaceChildren(...entries);
}

// Names come from every version, so that past reviews can still name categories that were merged away.
async function loadCategoryNames(versionNumbers) {
  const versions = await Promise.all(versionNumbers.map(getTaxonomyVersion));
  for (const category of versions.flatMap((version) => version.categories)) categoryNames.set(category.category_id, category.name);
}

async function refreshTaxonomyView() {
  try {
    const [taxonomy, changeSets, changeLog, versionNumbers] = await Promise.all([getActiveTaxonomy(), getChangeSets(), getChangeLog(), getTaxonomyVersions()]);
    await loadCategoryNames(versionNumbers);
    byId("taxonomy-summary").textContent = `Version ${taxonomy.version_number}, ${taxonomy.categories.length} categories. The model can suggest changes, and nothing changes until you approve it.`;
    byId("taxonomy-tree").replaceChildren(renderCategoryOverview(taxonomy.categories));
    renderChangeSets(changeSets);
    renderVersionHistory(changeLog, versionNumbers, taxonomy.version_number);
    dispatchEvent(new Event("taxonomy-changed"));
  } catch (error) {
    showMessage(byId("taxonomy-error"), error.message);
  }
}

async function findImprovements() {
  const startedAt = performance.now();
  const status = byId("improvement-status");
  const button = byId("find-improvements");
  button.disabled = true;
  status.textContent = "Looking through past classifications. This can take several minutes with a local model.";
  await runChange(async () => {
    const changeSet = await createProposals();
    const seconds = Math.round((performance.now() - startedAt) / 1000);
    status.textContent = `Found ${countOf(changeSet.proposals.length, "proposal")} in ${seconds} s.`;
  });
  if (!byId("taxonomy-error").hidden) status.textContent = "";
  button.disabled = false;
}

function initialize() {
  isInitialized = true;
  const reviewerInput = byId("reviewer-name");
  reviewerInput.value = readStoredValue("localStorage", REVIEWER_NAME_KEY, "");
  reviewerInput.addEventListener("change", () => storeValue("localStorage", REVIEWER_NAME_KEY, reviewerInput.value.trim()));
  byId("find-improvements").addEventListener("click", findImprovements);
}

export function openTaxonomyView() {
  if (!isInitialized) initialize();
  refreshTaxonomyView();
}
