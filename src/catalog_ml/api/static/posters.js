// Illustrated posters drawn from a movie's genre. No studio artwork is used.

import { createElement, createSvgElement } from "./dom.js";

const POSTER_WIDTH = 200;
const POSTER_HEIGHT = 300;

// Most distinctive genres first, so "Horror, Thriller" is drawn as horror.
const GENRE_PRIORITY = ["Horror", "Western", "War", "Film-Noir", "Musical", "Sci-Fi", "Animation", "Fantasy", "Crime", "Mystery", "Romance", "Documentary", "Adventure", "Action", "Thriller", "Comedy", "Children", "Drama"];

const shape = createSvgElement;
const circle = (cx, cy, r, fill, extra = {}) => shape("circle", { cx, cy, r, fill, ...extra });
const path = (d, fill, extra = {}) => shape("path", { d, fill, ...extra });
const repeat = (count, draw) => Array.from({ length: count }, (_, index) => draw(index));

// A small seeded generator, so the same movie always gets the same poster.
function createRandom(seed) {
  let state = (seed * 2654435761) >>> 0;
  return (minimum, maximum) => {
    state = (Math.imul(state ^ (state >>> 15), 2246822519) + 3266489917) >>> 0;
    return minimum + (state / 4294967296) * (maximum - minimum);
  };
}

function drawHauntedHill([, light, dark], random) {
  const moonX = random(60, 140);
  return [
    circle(moonX, 105, 58, light),
    path("M0 215Q60 170 110 190T200 175V300H0z", dark),
    path("M88 192V128l14-22 14 22v-14l10-16 10 16v84z", dark),
    path("M98 140h7v12h-7zM120 134h7v12h-7z", light),
    path("M30 205l4-60-14-22M34 165l16-20M34 150l-4-20", "none", { stroke: dark, "stroke-width": 4 }),
  ];
}

function drawDesert([, light, dark], random) {
  return [
    circle(random(60, 140), 130, 46, light),
    path("M0 190h28l8-62h44l10 62h34l6-34h38l8 34h24v110H0z", dark, { opacity: 0.55 }),
    path("M0 218q100-24 200 0v82H0z", dark),
    path("M150 226v-66M150 200h-16v-20M150 190h15v-18", "none", { stroke: dark, "stroke-width": 9, "stroke-linecap": "round" }),
  ];
}

function drawSearchlights([, light, dark], random) {
  const lean = random(-30, 30);
  return [
    path(`M50 220L${70 + lean} 0h52z`, light, { opacity: 0.75 }),
    path(`M150 220L${40 + lean} 0H${100 + lean}z`, light, { opacity: 0.45 }),
    path("M0 210l30-14 26 10 40-22 34 18 30-12 40 16v94H0z", dark),
  ];
}

function drawWindowBlinds([, light, dark], random) {
  const tilt = random(-14, 14);
  return [
    ...repeat(8, (index) => path(`M0 ${20 + index * 26}l200 ${tilt}v12L0 ${32 + index * 26}z`, light, { opacity: 0.85 })),
    path("M62 300v-70q4-26 28-32v-14q-12-8-12-26l-22-4q14-10 24-10l6-24h34l6 24q14 0 26 10l-24 4q0 18-12 26v14q26 6 30 32v70z", dark),
  ];
}

function drawRecord([, light, dark], random) {
  const centerX = random(80, 120);
  return [
    circle(centerX, 120, 92, dark),
    ...[78, 64, 50].map((radius) => circle(centerX, 120, radius, "none", { stroke: light, "stroke-width": 1.5, opacity: 0.6 })),
    circle(centerX, 120, 32, light),
    circle(centerX, 120, 5, dark),
  ];
}

function drawPlanet([, light, dark], random) {
  const centerX = random(80, 120);
  const ring = { fill: "none", stroke: light, "stroke-width": 6, transform: `rotate(${random(-28, -8)} ${centerX} 118)` };
  return [
    ...repeat(26, () => circle(random(0, 200), random(0, 290), random(0.8, 2.2), light)),
    shape("ellipse", { cx: centerX, cy: 118, rx: 92, ry: 20, ...ring }),
    circle(centerX, 118, 54, light),
    path(`M${centerX - 54} 118a54 54 0 0 0 108 0q-54 26-108 0z`, dark, { opacity: 0.45 }),
    shape("path", { d: `M${centerX - 92} 118a92 20 0 0 0 184 0`, ...ring }),
    circle(random(20, 60), 220, 12, light, { opacity: 0.7 }),
  ];
}

function drawBalloons([, light, dark], random) {
  const colors = [light, dark, light, dark, light];
  return colors.map((color, index) => {
    const centerX = 28 + index * 36;
    const centerY = random(60, 150);
    return shape("g", {}, path(`M${centerX} ${centerY + 30}Q${centerX + 10} 220 100 300`, "none", { stroke: dark, "stroke-width": 1.5 }), shape("ellipse", { cx: centerX, cy: centerY, rx: 25, ry: 31, fill: color }), shape("ellipse", { cx: centerX - 8, cy: centerY - 11, rx: 5, ry: 8, fill: "#fff", opacity: 0.55 }));
  });
}

function drawCastle([, light, dark], random) {
  return [
    circle(random(40, 160), 84, 36, light),
    path("M0 230Q100 150 200 230V300H0z", dark),
    path("M64 200v-62l12-26 12 26v14h10v-46l14-34 14 34v46h10v-22l11-24 11 24v70z", dark),
    path("M106 130h9v16h-9z", light),
  ];
}

function drawSpiral([, light, dark], random) {
  const start = random(0, 6);
  const points = repeat(150, (index) => {
    const angle = start + index * 0.22;
    return `${100 + Math.cos(angle) * index * 0.92} ${125 + Math.sin(angle) * index * 0.92}`;
  });
  return [path(`M${points.join("L")}`, "none", { stroke: light, "stroke-width": 7 }), circle(100, 125, 11, dark)];
}

function drawOverlappingCircles([, light, dark], random) {
  const height = random(105, 135);
  return [circle(76, height, 56, light), circle(126, height + 8, 56, dark, { opacity: 0.8 }), path("M0 232q50-16 100 0t100 0v68H0z", dark, { opacity: 0.35 })];
}

function drawLens([, light, dark], random) {
  const turn = random(0, 60);
  return [circle(100, 125, 82, dark), ...repeat(6, (index) => path("M100 125L100 50A75 75 0 0 1 165 87z", light, { opacity: 0.35 + index * 0.1, transform: `rotate(${turn + index * 60} 100 125)` })), circle(100, 125, 24, dark)];
}

function drawMountains([, light, dark], random) {
  const peak = random(70, 130);
  return [
    circle(peak + 40, 84, 32, light),
    path(`M0 230L${peak} 96L200 230V300H0z`, dark, { opacity: 0.6 }),
    path(`M${peak} 96l-22 28 14-4 8 10 10-10 12 4z`, light),
    path("M0 250l54-62 40 40 40-54 66 76v50H0z", dark),
  ];
}

function drawBurst([, light, dark], random) {
  const centerX = random(60, 140);
  return [
    ...repeat(12, (index) => path(`M${centerX} 130L${centerX - 22} -190h44z`, light, { transform: `rotate(${index * 30 + 8} ${centerX} 130)`, opacity: 0.9 })),
    circle(centerX, 130, 40, dark),
    path(`M${centerX + 6} 104l-22 30h14l-6 24 24-32h-14z`, light),
  ];
}

function drawGrin([, light, dark], random) {
  return [
    circle(100, 122, 80, light),
    path("M48 128h104a52 52 0 0 1-104 0z", dark),
    path("M58 128h84v13H58z", "#fff"),
    circle(72, 94, 9, dark),
    circle(128, 94 + random(-8, 2), 9, dark),
  ];
}

function drawLitWindow([, light, dark], random) {
  const left = random(50, 80);
  return [
    path(`M${left} 60h70v104h-70z`, light),
    path(`M${left} 60h70v104h-70zM${left + 35} 60v104M${left} 108h70`, "none", { stroke: dark, "stroke-width": 5 }),
    path(`M${left} 236l-40 64h150l-40-64z`, light, { opacity: 0.4 }),
    path(`M${left + 24} 236v-40q0-16 11-18a9 9 0 1 1 8 0q11 2 11 18v40z`, dark),
  ];
}

const POSTER_STYLES = {
  Horror: { colors: ["#4a1020", "#f2d7a0", "#14060b"], draw: drawHauntedHill },
  Western: { colors: ["#e2743a", "#ffd98a", "#5a1f14"], draw: drawDesert },
  War: { colors: ["#4c5638", "#e9e0b4", "#1d2214"], draw: drawSearchlights },
  "Film-Noir": { colors: ["#3a3a3e", "#e8e6df", "#0f0f11"], draw: drawWindowBlinds },
  Crime: { colors: ["#27506b", "#f3c969", "#0c1c29"], draw: drawWindowBlinds },
  Musical: { colors: ["#e8467c", "#ffe08a", "#3c0c2a"], draw: drawRecord },
  "Sci-Fi": { colors: ["#123f5c", "#ffb27a", "#06182a"], draw: drawPlanet },
  Animation: { colors: ["#4fc0e8", "#ffd93b", "#c22a26"], draw: drawBalloons },
  Children: { colors: ["#ff9f43", "#fff0b8", "#2a7f9e"], draw: drawBalloons },
  Fantasy: { colors: ["#2f6f78", "#f7e3a1", "#0d2b33"], draw: drawCastle },
  Mystery: { colors: ["#7a2e1d", "#f4c88f", "#2a0d08"], draw: drawSpiral },
  Thriller: { colors: ["#d9432f", "#ffe9cf", "#2b0a08"], draw: drawSpiral },
  Romance: { colors: ["#f59a8b", "#ffe3d0", "#b3203f"], draw: drawOverlappingCircles },
  Documentary: { colors: ["#c9b28a", "#fff6df", "#3a2f1f"], draw: drawLens },
  Adventure: { colors: ["#f0a03c", "#fff1c9", "#7a2f1b"], draw: drawMountains },
  Action: { colors: ["#c8261f", "#ffc13b", "#2a0705"], draw: drawBurst },
  Comedy: { colors: ["#1f9aa8", "#ffd447", "#5a1a2b"], draw: drawGrin },
  Drama: { colors: ["#5b6f8c", "#ffe2a6", "#1a2233"], draw: drawLitWindow },
};

const TRAILING_YEAR_PATTERN = /\s*\((\d{4})\)\s*$/;
const TRAILING_ARTICLE_PATTERN = /^(.*), (The|A|An)$/i;

// "Matrix, The (1999)" becomes { name: "The Matrix", year: "1999" }.
export function readMovieTitle(catalogTitle) {
  const year = catalogTitle.match(TRAILING_YEAR_PATTERN)?.[1] ?? "";
  const mainTitle = catalogTitle.replace(TRAILING_YEAR_PATTERN, "").replace(/\s*\([^)]*\)/g, "").trim() || catalogTitle;
  return { name: mainTitle.replace(TRAILING_ARTICLE_PATTERN, "$2 $1"), year };
}

// Draw one of the movie's two most distinctive genres, so a list of similar movies still looks varied.
function choosePosterGenre(movie) {
  const knownGenres = GENRE_PRIORITY.filter((genre) => movie.genres.includes(genre)).slice(0, 2);
  return knownGenres.length > 0 ? knownGenres[movie.item_id % knownGenres.length] : "Drama";
}

export function renderPoster(movie) {
  const { colors, draw } = POSTER_STYLES[choosePosterGenre(movie)];
  const { name, year } = readMovieTitle(movie.title);
  const artwork = shape("svg", { viewBox: `0 0 ${POSTER_WIDTH} ${POSTER_HEIGHT}`, preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true" }, draw(colors, createRandom(movie.item_id)));
  return createElement("div", { class: "poster", style: `--sky:${colors[0]};--shade:${colors[2]}`, title: movie.title }, artwork, createElement("h3", {}, name), createElement("p", {}, year));
}
