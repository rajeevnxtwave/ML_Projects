// Entry point: switches between the three views and shows the service status.

import { getHealth } from "./api.js";
import { byId } from "./dom.js";
import { openClassifyView } from "./classify_view.js";
import { openRecommendView } from "./recommend_view.js";
import { openTaxonomyView } from "./taxonomy_view.js";

const VIEW_OPENERS = { classify: openClassifyView, recommend: openRecommendView, taxonomy: openTaxonomyView };

function showCurrentView() {
  const requestedView = location.hash.slice(1);
  const viewName = requestedView in VIEW_OPENERS ? requestedView : "classify";
  document.body.dataset.view = viewName;
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== `view-${viewName}`;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${viewName}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  scrollTo(0, 0);
  VIEW_OPENERS[viewName]();
}

async function refreshServiceStatus() {
  const status = byId("service-status");
  try {
    const health = await getHealth();
    status.textContent = health.active_taxonomy_version ? `Category tree version ${health.active_taxonomy_version}` : "Connected";
  } catch {
    status.textContent = "Server not responding";
  }
}

addEventListener("hashchange", showCurrentView);
addEventListener("taxonomy-changed", refreshServiceStatus);
showCurrentView();
refreshServiceStatus();
