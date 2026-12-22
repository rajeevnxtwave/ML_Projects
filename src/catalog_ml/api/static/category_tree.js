// Pictures of the category tree: the full overview, and the route to one category.

import { createElement, createSvgElement } from "./dom.js";

const childrenOf = (categories, parentId) => categories.filter((category) => category.parent_id === parentId);

export function categoryPath(categories, categoryId) {
  const path = [];
  let category = categories.find((candidate) => candidate.category_id === categoryId);
  while (category) {
    path.unshift(category);
    category = categories.find((candidate) => candidate.category_id === category.parent_id);
  }
  return path;
}

function renderBranch(categories, category) {
  const children = childrenOf(categories, category.category_id);
  return createElement(
    "li",
    {},
    createElement("details", { class: "category" }, createElement("summary", {}, category.name), createElement("p", {}, category.description || "No description yet.")),
    children.length > 0 && createElement("ul", {}, children.map((child) => renderBranch(categories, child))),
  );
}

// One hanging sign per top-level category, with everything filed under it.
export function renderCategoryOverview(categories) {
  const signs = childrenOf(categories, null).map((rootCategory) =>
    createElement(
      "section",
      { class: "sign" },
      createElement("h3", {}, rootCategory.name),
      createElement("p", {}, rootCategory.description),
      createElement("ul", {}, childrenOf(categories, rootCategory.category_id).map((child) => renderBranch(categories, child))),
    ),
  );
  return createElement("div", { class: "signs" }, signs);
}

function renderRouteColumn(siblings, chosenId) {
  return createElement(
    "ul",
    {},
    siblings.map((category) => {
      const isChosen = category.category_id === chosenId;
      return createElement("li", { class: isChosen ? "stop chosen" : "stop", "aria-current": isChosen && "true" }, category.name);
    }),
  );
}

function drawConnections(route, drawing) {
  const routeBox = route.getBoundingClientRect();
  const chosenStops = [...route.querySelectorAll(".chosen")].map((stop) => stop.getBoundingClientRect());
  drawing.setAttribute("viewBox", `0 0 ${routeBox.width} ${routeBox.height}`);
  drawing.replaceChildren();
  for (let index = 1; index < chosenStops.length; index += 1) {
    const startX = chosenStops[index - 1].right - routeBox.left;
    const startY = chosenStops[index - 1].top + chosenStops[index - 1].height / 2 - routeBox.top;
    const endX = chosenStops[index].left - routeBox.left;
    const endY = chosenStops[index].top + chosenStops[index].height / 2 - routeBox.top;
    const middleX = (startX + endX) / 2;
    drawing.append(createSvgElement("path", { d: `M${startX} ${startY}C${middleX} ${startY} ${middleX} ${endY} ${endX} ${endY}` }));
  }
}

// Every level of the tree side by side, with the chosen category at each level joined by a line.
export function renderCategoryRoute(categories, categoryId) {
  const path = categoryPath(categories, categoryId);
  const columns = path.length > 0 ? path.map((category) => renderRouteColumn(childrenOf(categories, category.parent_id), category.category_id)) : [renderRouteColumn(childrenOf(categories, null), null)];
  const drawing = createSvgElement("svg", { "aria-hidden": "true" });
  const route = createElement("div", { class: path.length > 0 ? "route" : "route unmatched" }, drawing, columns);
  new ResizeObserver(() => drawConnections(route, drawing)).observe(route);
  return route;
}
