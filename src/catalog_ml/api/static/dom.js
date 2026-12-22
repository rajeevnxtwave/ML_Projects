// Small helpers for building the page. Text from the API is only ever inserted as text, never as HTML.

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

function applyProperties(element, properties) {
  for (const [name, value] of Object.entries(properties)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else element.setAttribute(name, value === true ? "" : value);
  }
}

export function createElement(tag, properties = {}, ...children) {
  const element = document.createElement(tag);
  applyProperties(element, properties);
  element.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

export function createSvgElement(tag, properties = {}, ...children) {
  const element = document.createElementNS(SVG_NAMESPACE, tag);
  applyProperties(element, properties);
  element.append(...children.flat());
  return element;
}

export const byId = (id) => document.getElementById(id);

export function showMessage(element, message) {
  element.textContent = message ?? "";
  element.hidden = !message;
}

// Build a row of radio buttons that looks like one segmented control.
export function renderSegments(fieldset, groupName, options, selectedValue, onChange) {
  for (const option of options) {
    const input = createElement("input", { type: "radio", name: groupName, id: `${groupName}-${option.value}`, value: option.value, checked: option.value === selectedValue, onchange: () => onChange(option.value) });
    fieldset.append(input, createElement("label", { for: input.id }, option.label));
  }
}

// Ask before a change that affects everyone. Resolves to null when cancelled.
export function askForConfirmation({ title, text, buttonLabel, needsReason = false }) {
  const dialog = byId("confirm-dialog");
  const reasonInput = byId("confirm-reason");
  byId("confirm-title").textContent = title;
  byId("confirm-text").textContent = text;
  byId("confirm-button").textContent = buttonLabel;
  byId("confirm-reason-row").hidden = !needsReason;
  reasonInput.required = needsReason;
  reasonInput.value = "";
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm" ? { reason: reasonInput.value.trim() } : null), { once: true });
  });
}
