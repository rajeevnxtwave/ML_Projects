// Remember values in the browser. Storage can be full or blocked, and the page must work without it.

export function readStoredValue(storageName, key, fallback) {
  try {
    return JSON.parse(window[storageName].getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
}

export function storeValue(storageName, key, value) {
  try {
    window[storageName].setItem(key, JSON.stringify(value));
  } catch {
    // Nothing to do: the value stays on screen, it is only not remembered.
  }
}
