// Recommend view: build a viewing history and see the ranked movies update after every change.

import { getMovies, recommendMovies, searchMovies } from "./api.js";
import { byId, createElement, renderSegments } from "./dom.js";
import { readMovieTitle, renderPoster } from "./posters.js";

const RECOMMENDATION_COUNT = 10;
const SEARCH_DELAY_MILLISECONDS = 180;
const SECONDS_PER_DAY = 86_400;
const DEVICES = [
  { value: "tv", label: "TV" },
  { value: "laptop", label: "Laptop" },
  { value: "tablet", label: "Tablet" },
  { value: "mobile", label: "Phone" },
];

// Each hour falls inside the matching range in prompts/user_history_text/v1.yaml.
const DAYPARTS = [
  { value: "morning", label: "Morning", hour: 9 },
  { value: "afternoon", label: "Afternoon", hour: 14 },
  { value: "evening", label: "Evening", hour: 19 },
  { value: "late-night", label: "Late night", hour: 2 },
];

// Presets use MovieLens IDs. Each title is checked, because another catalog can use the same IDs for other movies.
const VIEWER_PRESETS = [
  { label: "Animation fan", movies: [[1, "Toy Story", 5], [2355, "Bug's Life", 4], [4886, "Monsters, Inc.", 4]] },
  { label: "Horror fan", movies: [[1258, "Shining", 5], [1997, "Exorcist", 4], [2710, "Blair Witch", 3]] },
  { label: "Rom-com fan", movies: [[597, "Pretty Woman", 4], [1307, "When Harry Met Sally", 5], [539, "Sleepless in Seattle", 4]] },
  { label: "Crime fan", movies: [[858, "Godfather", 5], [1213, "Goodfellas", 5], [296, "Pulp Fiction", 4]] },
];

// Newest first. Each entry is { movie, rating }.
let viewingHistory = [];
let device = "tv";
let daypart = "evening";
let latestRequestNumber = 0;
let latestSearchNumber = 0;
let searchTimer;
let highlightedOption = -1;
let isInitialized = false;

function chooseCurrentDaypart() {
  const hour = new Date().getHours();
  if (hour < 5 || hour >= 22) return "late-night";
  if (hour < 12) return "morning";
  return hour < 17 ? "afternoon" : "evening";
}

// The model reads the clock in UTC, so today's date and the chosen hour are written as if they were UTC.
function buildContextTimestamp() {
  const today = new Date();
  const { hour } = DAYPARTS.find((candidate) => candidate.value === daypart);
  return Date.UTC(today.getFullYear(), today.getMonth(), today.getDate(), hour) / 1000;
}

function buildRequest() {
  const contextTimestamp = buildContextTimestamp();
  const history = viewingHistory.map(({ movie, rating }, position) => ({ item_id: movie.item_id, rating, timestamp: contextTimestamp - (position + 1) * SECONDS_PER_DAY }));
  return { history, context: { timestamp: contextTimestamp, device }, top_n: RECOMMENDATION_COUNT };
}

function renderRatingPicker(entry) {
  const { name } = readMovieTitle(entry.movie.title);
  return createElement(
    "div",
    { class: "stars", role: "group", "aria-label": `Rating for ${name}` },
    [1, 2, 3, 4, 5].map((rating) =>
      createElement("button", { type: "button", class: rating <= entry.rating ? "lit" : "", "aria-label": `${rating} of 5`, "aria-pressed": String(rating === entry.rating), onclick: () => changeRating(entry, rating) }, "★"),
    ),
  );
}

function renderViewingHistory() {
  const rows = viewingHistory.map((entry) => {
    const { name, year } = readMovieTitle(entry.movie.title);
    return createElement(
      "li",
      {},
      createElement("span", { class: "watched-title" }, name, " ", createElement("small", {}, year)),
      renderRatingPicker(entry),
      createElement("button", { type: "button", class: "quiet", "aria-label": `Remove ${name}`, onclick: () => removeFromHistory(entry) }, "Remove"),
    );
  });
  if (rows.length === 0) rows.push(createElement("li", { class: "empty" }, "No history yet, so the model treats this as a new viewer."));
  byId("viewing-history").replaceChildren(...rows);
}

function updateHistory(newHistory) {
  viewingHistory = newHistory;
  renderViewingHistory();
  refreshRecommendations();
}

function addToHistory(movie, rating = 5) {
  if (viewingHistory.some((entry) => entry.movie.item_id === movie.item_id)) return;
  updateHistory([{ movie, rating }, ...viewingHistory]);
}

const removeFromHistory = (entry) => updateHistory(viewingHistory.filter((candidate) => candidate !== entry));
const changeRating = (entry, rating) => updateHistory(viewingHistory.map((candidate) => (candidate === entry ? { ...entry, rating } : candidate)));

function renderRecommendedMovie(movie, position) {
  const { name } = readMovieTitle(movie.title);
  return createElement(
    "li",
    {},
    renderPoster(movie),
    createElement("p", { class: "movie-facts" }, createElement("strong", {}, `${position + 1}`), createElement("span", {}, movie.genres.slice(0, 3).join(", ")), createElement("span", { class: "score" }, `Score ${movie.score.toFixed(2)}`)),
    createElement("button", { type: "button", class: "quiet", "aria-label": `Add ${name} to the history`, onclick: () => addToHistory(movie) }, "Seen it, loved it"),
  );
}

function renderRecommendations(response) {
  byId("recommendation-results").replaceChildren(
    createElement("h2", {}, viewingHistory.length > 0 ? "Watch next" : "For a new viewer"),
    createElement("ol", { class: "posters" }, response.items.map(renderRecommendedMovie)),
    createElement("section", { class: "model-text" }, createElement("div", {}, createElement("h2", {}, "What the model read"), createElement("p", {}, "This text is its only input. Scores rank movies against each other and are not percentages.")), createElement("blockquote", {}, response.user_text)),
  );
}

function renderRecommendationError(error) {
  const isUntrained = error.status === 503;
  byId("recommendation-results").replaceChildren(
    createElement(
      "div",
      { class: "notice" },
      createElement("p", {}, isUntrained ? "The recommender has not been trained on this server yet. Train it, then reload this page:" : error.message),
      isUntrained && createElement("code", {}, "catalog-ml recommender-train"),
    ),
  );
}

async function refreshRecommendations() {
  latestRequestNumber += 1;
  const requestNumber = latestRequestNumber;
  const results = byId("recommendation-results");
  results.setAttribute("aria-busy", "true");
  if (!results.hasChildNodes()) results.append(createElement("p", { class: "loading" }, "Loading the model. The first request takes a few seconds."));
  try {
    const response = await recommendMovies(buildRequest());
    if (requestNumber === latestRequestNumber) renderRecommendations(response);
  } catch (error) {
    if (requestNumber === latestRequestNumber) renderRecommendationError(error);
  }
  if (requestNumber === latestRequestNumber) results.removeAttribute("aria-busy");
}

function closeSearchResults() {
  latestSearchNumber += 1;
  highlightedOption = -1;
  byId("movie-search-results").hidden = true;
  byId("movie-search").setAttribute("aria-expanded", "false");
  byId("movie-search").removeAttribute("aria-activedescendant");
}

function pickSearchResult(movie) {
  byId("movie-search").value = "";
  closeSearchResults();
  addToHistory(movie);
}

function renderSearchResults(movies) {
  highlightedOption = -1;
  const options = movies.map((movie, index) => {
    const { name, year } = readMovieTitle(movie.title);
    return createElement("li", { id: `movie-option-${index}`, role: "option", "aria-selected": "false", onpointerdown: (event) => event.preventDefault(), onclick: () => pickSearchResult(movie) }, name, " ", createElement("small", {}, year));
  });
  byId("movie-search-results").replaceChildren(...(options.length > 0 ? options : [createElement("li", { class: "empty" }, "No movie with that title")]));
  byId("movie-search-results").hidden = false;
  byId("movie-search").setAttribute("aria-expanded", "true");
}

async function runSearch() {
  const query = byId("movie-search").value.trim();
  if (!query) return closeSearchResults();
  latestSearchNumber += 1;
  const searchNumber = latestSearchNumber;
  try {
    const movies = await searchMovies(query);
    if (searchNumber === latestSearchNumber) renderSearchResults(movies);
  } catch (error) {
    if (searchNumber === latestSearchNumber) renderRecommendationError(error);
  }
}

function moveHighlight(step) {
  const options = [...byId("movie-search-results").querySelectorAll("[role=option]")];
  if (options.length === 0) return;
  highlightedOption = (highlightedOption + step + options.length) % options.length;
  options.forEach((option, index) => option.setAttribute("aria-selected", String(index === highlightedOption)));
  byId("movie-search").setAttribute("aria-activedescendant", options[highlightedOption].id);
}

function handleSearchKey(event) {
  if (event.key === "Escape") return closeSearchResults();
  if (byId("movie-search-results").hidden) return;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    moveHighlight(event.key === "ArrowDown" ? 1 : highlightedOption < 0 ? 0 : -1);
  }
  if (event.key === "Enter") {
    event.preventDefault();
    byId(`movie-option-${Math.max(0, highlightedOption)}`)?.click();
  }
}

async function loadViewerPresets() {
  const moviesById = new Map();
  try {
    const movies = await getMovies(VIEWER_PRESETS.flatMap((preset) => preset.movies.map(([movieId]) => movieId)));
    for (const movie of movies) moviesById.set(movie.item_id, movie);
  } catch {
    // The recommendation request reports the same problem, with instructions.
  }
  return VIEWER_PRESETS.map((preset) => ({
    label: preset.label,
    history: preset.movies.filter(([movieId, title]) => moviesById.get(movieId)?.title.includes(title)).map(([movieId, , rating]) => ({ movie: moviesById.get(movieId), rating })),
  })).filter((preset) => preset.history.length > 0);
}

async function initialize() {
  isInitialized = true;
  daypart = chooseCurrentDaypart();
  renderSegments(byId("device-choices"), "device", DEVICES, device, (value) => {
    device = value;
    refreshRecommendations();
  });
  renderSegments(byId("daypart-choices"), "daypart", DAYPARTS, daypart, (value) => {
    daypart = value;
    refreshRecommendations();
  });
  const searchInput = byId("movie-search");
  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(runSearch, SEARCH_DELAY_MILLISECONDS);
  });
  searchInput.addEventListener("keydown", handleSearchKey);
  searchInput.addEventListener("blur", closeSearchResults);
  renderViewingHistory();
  const presets = await loadViewerPresets();
  const presetButtons = [...presets, { label: "New viewer", history: [] }].map((preset) => createElement("button", { type: "button", onclick: () => updateHistory(preset.history) }, preset.label));
  byId("viewer-presets").append(...presetButtons);
  updateHistory(presets[0]?.history ?? []);
}

export function openRecommendView() {
  if (!isInitialized) initialize();
}
