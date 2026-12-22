// Calls to the Catalog ML API.

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

function describeErrorDetail(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((problem) => `${problem.loc?.at(-1) ?? "input"}: ${problem.msg}`).join("; ");
  return "The server could not complete the request.";
}

async function sendRequest(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError("The server did not respond. Check that it is still running.", 0);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(describeErrorDetail(body?.detail), response.status);
  return body;
}

const postJson = (path, body) => sendRequest(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body ?? {}) });

export const getHealth = () => sendRequest("health");
export const getActiveTaxonomy = () => sendRequest("v1/taxonomy");
export const getChangeLog = () => sendRequest("v1/taxonomy/changelog");
export const getTaxonomyVersions = () => sendRequest("v1/taxonomy/versions");
export const getTaxonomyVersion = (versionNumber) => sendRequest(`v1/taxonomy/versions/${versionNumber}`);
export const getChangeSets = () => sendRequest("v1/taxonomy/change-sets");
export const createProposals = () => postJson("v1/taxonomy/proposals");
export const applyChangeSet = (changeSetId, reviewer) => postJson(`v1/taxonomy/change-sets/${encodeURIComponent(changeSetId)}/apply`, { reviewer });
export const discardChangeSet = (changeSetId, reviewer) => postJson(`v1/taxonomy/change-sets/${encodeURIComponent(changeSetId)}/discard`, { reviewer });
export const rollBackTaxonomy = (versionNumber, reviewer, reason) => postJson("v1/taxonomy/rollback", { target_version_number: versionNumber, reviewer, reason });

export function reviewProposal(changeSetId, proposalId, approve, reviewer) {
  return postJson(`v1/taxonomy/change-sets/${encodeURIComponent(changeSetId)}/proposals/${encodeURIComponent(proposalId)}/review`, { approve, reviewer });
}

export async function classifyProduct(product) {
  return (await postJson("v1/classify", { products: [product] })).results[0];
}

export async function recommendMovies(request) {
  return (await postJson("v1/recommendations", { requests: [request] })).responses[0];
}

export const searchMovies = (query) => sendRequest(`v1/catalog/items?${new URLSearchParams({ query, limit: "8" })}`);
export const getMovies = (movieIds) => sendRequest(`v1/catalog/items?${new URLSearchParams(movieIds.map((movieId) => ["item_id", movieId]))}`);
