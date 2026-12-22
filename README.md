# Catalog ML

This repository has two modules that share configuration, logging, data loading, LLM access and evaluation code:

1. **LLM product classification and taxonomy improvement.** This part is inspired by Shopify's write-up, [*Beyond classification: How AI agents are evolving Shopify's product taxonomy at scale*](https://shopify.engineering/product-taxonomy-at-scale) (October 2025). An LLM puts products into a versioned category taxonomy. The same LLM then looks at its own results to find weak spots in the taxonomy and proposes fixes. A human reviews each fix, and approved fixes become a new taxonomy version.
2. **GenRec-style text-based recommendation.** This part is inspired by Netflix's paper, [*GenRec: An LLM-Backed Recommendation Ranker at Netflix*](https://arxiv.org/html/2608.10257v2) (arXiv 2608.10257). A user's history and context are written out as plain text. A text encoder reads that text, and a catalog-aware head scores every item in one matrix product. This replaces thousands of hand-made features. The repository also includes "old way" baselines for comparison.

Every number in this README was measured in this repository on CPU (4 cores, no GPU). Where a result was not measured, the text says so.

---

## Architecture

```mermaid
flowchart LR
  subgraph common[catalog_ml.common]
    CFG[config + .env] --- LOG[logging] --- DATA[data loading]
    LLM[LLM client: retries, timeouts, 429s, cache, cost ledger, fallback]
    PROMPTS[versioned prompt files] --- SAFE[untrusted-text guard]
    EMB[sentence encoder]
  end

  subgraph part1[Part 1: taxonomy]
    STORE[(Taxonomy store: versions/vNNNN.json, active pointer, changelog)]
    CLS[ProductClassifier: shortlist -> LLM -> schema check]
    ANA[Analyzers: structural + product-driven]
    PROP[LLM proposer] --> JUDGE[LLM judge]
    CS[(Pending change sets)]
    REVIEW{Human review}
    APPLY[Apply -> new version -> re-classify affected -> before/after report]
    STORE --> CLS --> ANA --> PROP
    JUDGE --> CS --> REVIEW --> APPLY --> STORE
  end

  subgraph part2[Part 2: recommender]
    SPLIT[Time-based split] --> V[History-to-text converter]
    V --> ENC[Text encoder + pooling: h]
    ENC --> HEAD[Catalog scoring head: h x all item embeddings]
    HEAD --> TOPN[Top-N with batching + LRU cache]
    BASE[Baselines: popularity, co-occurrence, LightGBM]
  end

  EVAL[catalog_ml.evaluation: classification + ranking metrics, reports]
  API[FastAPI: /v1/classify, /v1/taxonomy/*, /v1/recommendations, /v1/catalog/items, /health]
  WEB[Web interface: classify, recommend, taxonomy review] --> API

  common --> part1
  common --> part2
  part1 --> EVAL
  part2 --> EVAL
  part1 --> API
  part2 --> API
```

### Folder layout

```
src/catalog_ml/
  common/        config, logging, data loading, reproducibility, text safety,
                 prompt library, sentence encoder, llm/ (providers, client, cache, usage)
  taxonomy/      models, operations (add/merge/split/rename/describe), store, change sets
  classifier/    schemas, candidate shortlist, ProductClassifier
  improvement/   structural + product analysis, findings synthesis, proposer, judge,
                 pipeline, re-classification, end-to-end workflow
  recommender/   data preparation + time split, history-to-text, model, training,
                 inference, baselines, offline evaluation, workflow, CLI commands
  evaluation/    classification metrics, label carry-forward, ranking metrics, reports
  api/           FastAPI app, request/response schemas, and static/ (the web interface)
  cli.py         `catalog-ml` command
docs/images/     screenshots of the web interface
prompts/         versioned prompt and template files (YAML + Jinja)
configs/         default.yaml, movielens.env, seed-taxonomy selection, sample product spec
data/sample/     seed taxonomy, 147 labelled products, synthetic MovieLens-format sample
scripts/         build seed taxonomy, generate sample data, download MovieLens
data/sample/api_examples/  sample requests and captured responses for the API
tests/           unit/, integration/ (mocked LLM, tiny offline encoder), smoke/
```

---

## Setup

Requirements: Python 3.11 or newer (developed on 3.13), about 8 GB RAM for the local 1.5B LLM, and no GPU.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
cp .env.example .env          # then edit if you want another LLM provider
make test                     # 115 tests, no downloads needed
```

The first real run downloads `Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB) and `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) from Hugging Face.

### Configuration

All settings live in `configs/default.yaml`. You can override any of them with an environment variable named `CATALOG_ML_<SECTION>__<KEY>`, for example `CATALOG_ML_LLM__MODEL_NAME`. Secrets such as `CATALOG_ML_LLM__API_KEY` are read only from the environment or `.env` and are never written to YAML. `.env.example` lists the common overrides.

**LLM providers.** Set the provider with `llm.provider`:

| Provider | Use it for |
| --- | --- |
| `transformers_local` (default) | An open instruct model run in-process. No server or key is needed. |
| `openai_compatible` | Any OpenAI-style `/chat/completions` endpoint, including local Ollama, vLLM and llama.cpp. Set `llm.base_url`. |
| `anthropic` | The Anthropic Messages API. Set the key in the environment. |
| `fake` | A deterministic, offline provider used by the tests. |

---

## How to run

### Part 1: classification and taxonomy improvement

```bash
catalog-ml taxonomy-init                 # version 1 from data/sample/taxonomy/seed_taxonomy.json
catalog-ml classify                      # classify the 147 labelled products with the active version
catalog-ml evaluate --version 1          # writes artifacts/reports/classification/v0001.{json,md}
catalog-ml improve                       # analyze, propose, judge -> pending change set
catalog-ml show-change-set --change-set cs-...
catalog-ml review --change-set cs-... --reviewer alice --approve prop-a prop-b --reject prop-c --note "..."
catalog-ml apply  --change-set cs-... --reviewer alice    # new version, re-classify affected, before/after report
catalog-ml rollback --to-version 1 --reviewer alice --reason "..."
catalog-ml changelog
```

A change set can only be applied after every proposal in it has been reviewed. It must also have been built on the version that is active now. Only approved proposals are applied. Versions are immutable, and a rollback only moves the active pointer and records the reason in the change log.

To rebuild the sample data, run `python scripts/build_seed_taxonomy.py` (this downloads Shopify's open taxonomy from GitHub), then `python scripts/generate_sample_products.py`.

### Part 2: GenRec-style recommender

```bash
# On the bundled synthetic sample (runs in seconds):
catalog-ml recommender-train && catalog-ml recommender-evaluate

# On MovieLens latest-small (downloaded, not committed; see "Data"):
python scripts/download_movielens.py
set -a; . configs/movielens.env; set +a
catalog-ml recommender-train
catalog-ml recommender-evaluate --checkpoint artifacts/recommender/movielens/checkpoints/best.pt
```

Training writes `best.pt` and `last.pt` checkpoints. It logs parameters and metrics per epoch to MLflow, in a local SQLite database at `artifacts/mlflow.db`; view them with `mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db`. The loss is set with `recommender.loss_name`: either `full_softmax` over the whole catalog, or `sampled_softmax` with `sampled_negative_count`. Each example's loss is weighted by its rating when `rating_weighted_loss` is on.

### Web interface

Start the server with `make serve` and open <http://localhost:8000>. The page has three views:

![Classify view with the route through the category tree](docs/images/web_interface_classify.png)
![Recommend view with illustrated posters](docs/images/web_interface_recommend.png)

- **Classify:** describe a product, or try one of the 8 samples. Each result shows the route through the category tree, the confidence, the reason and the other shortlisted categories. Products run one at a time, so each result appears as soon as it is ready.
- **Recommend:** build a viewing history by searching the catalog and rating titles, and choose a device and time of day. The top 10 updates after every change, next to the exact text the model read. It needs a trained checkpoint. To use the MovieLens one, start the server with `set -a; . configs/movielens.env; set +a; make serve`.
- **Taxonomy:** browse the category tree, ask the model for improvements (run `catalog-ml classify` once first, because it learns from those results), approve or reject each proposal, apply the approved ones, and switch between versions.

The interface is plain HTML, CSS and JavaScript in `src/catalog_ml/api/static/`, with no build step and no requests to other sites. The posters are drawn from each movie's genres; no studio artwork is used. The bundled Barlow fonts are under the SIL Open Font License.

### API

```bash
make serve                         # or: uvicorn catalog_ml.api.app:create_app --factory --port 8000
docker build -t catalog-ml . && docker run -p 8000:8000 --env-file .env -v "$PWD/artifacts:/app/artifacts" catalog-ml
```

The image runs as a non-root user (`appuser`) and has a health check. Models are downloaded on first use; mount a Hugging Face cache at `/app/.cache/huggingface` to reuse one. Behind an HTTPS proxy that re-signs TLS, pass `--build-arg BASE_IMAGE=<a python:3.13-slim image that trusts the proxy CA>` and the proxy build args.

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Status, active taxonomy version, and whether the recommender is loaded |
| `POST /v1/classify` | Classify 1 to 32 products |
| `GET /v1/taxonomy`, `GET /v1/taxonomy/versions[/{n}]`, `GET /v1/taxonomy/changelog` | Read the taxonomy and its history |
| `POST /v1/taxonomy/proposals` | Run an improvement cycle and get a pending change set |
| `GET /v1/taxonomy/change-sets[?status=]`, `GET /v1/taxonomy/change-sets/{id}` | Read change sets |
| `POST /v1/taxonomy/change-sets/{id}/proposals/{pid}/review` | Approve or reject one proposal |
| `POST /v1/taxonomy/change-sets/{id}/apply` and `.../discard` | Release or close a change set |
| `POST /v1/taxonomy/rollback` | Make an earlier version active |
| `POST /v1/recommendations` | Top-N items for 1 to 32 requests, served in one batch |
| `GET /v1/catalog/items[?query=&item_id=&limit=]` | Search catalog titles, or look items up by ID |
| `GET /` | The web interface |

Request bodies over 64 KB are rejected with a 413. Unknown change sets and versions return 404. A change set that is not ready to apply returns 409.

#### Example requests and responses

These responses were captured from a real run against taxonomy version 2 and the MovieLens checkpoint. They are shortened only where marked.

```http
POST /v1/classify
{"products": [
  {"product_id": "demo-1", "title": "Stainless Steel French Press Coffee Maker 34 oz",
   "description": "Double-wall insulated French press for coffee and tea.", "attributes": {"material": "stainless steel"}},
  {"product_id": "demo-2", "title": "Orthopedic Memory Foam Dog Bed", "description": "Washable cover, for large dogs."}]}
```
```json
{"results": [
  {"product_id": "demo-1", "status": "classified", "category_id": "hg-11-2",
   "category_path": ["Home & Garden", "Kitchen & Dining", "Cookware & Bakeware"], "confidence": 1.0,
   "reason": "The product is a coffee maker which falls under cookware & bakeware.",
   "alternative_category_id": null, "taxonomy_version_number": 2, "prompt_version": "v1",
   "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
   "candidate_category_ids": ["hg-11-10", "hg-11-7", "sg-1-20", "hg-11-2", "aa-1-10", "aa-1-13", "aa-1-4", "aa-8-1"],
   "prompt_injection_suspected": false},
  {"product_id": "demo-2", "status": "no_matching_category", "category_id": null, "category_path": [],
   "confidence": 0.95, "reason": "The product does not match any of the given categories.", "...": "..."}]}
```

Both answers are wrong, and they are shown as measured. The French press should be in Kitchen Appliances, and the dog bed should be in the new Pet Supplies category, which was the first candidate. These are typical errors of a 1.5B model (see the results below). The request took about 22 seconds on CPU.

```http
POST /v1/recommendations
{"requests": [{"history": [{"item_id": 1, "timestamp": 1500000000, "rating": 5.0},
                           {"item_id": 2355, "timestamp": 1500100000, "rating": 4.5},
                           {"item_id": 4886, "timestamp": 1500200000, "rating": 4.0}],
               "context": {"timestamp": 1500300000, "device": "tv"}, "top_n": 5}]}
```
```json
{"responses": [{
  "user_text": "Context: it is afternoon on a Monday, and the member is using a tv.\nRecent activity: 3 titles rated in the past 7 days; last activity 1 day ago.\nMost recent titles, newest first:\n- Monsters, Inc. (2001) [Adventure, Animation, Children, Comedy, Fantasy]: rated 4 of 5, liked it\n- Bug's Life, A (1998) [Adventure, Animation, Children, Comedy]: rated 4.5 of 5, liked it\n- Toy Story (1995) [Adventure, Animation, Children, Comedy, Fantasy]: rated 5 of 5, liked it\nTask: recommend the title this member is most likely to watch and enjoy next.",
  "from_cache": false,
  "items": [
    {"item_id": 260,  "title": "Star Wars: Episode IV - A New Hope (1977)", "genres": ["Action", "Adventure", "Sci-Fi"], "score": 3.56146},
    {"item_id": 1356, "title": "Star Trek: First Contact (1996)", "genres": ["Action", "Adventure", "Sci-Fi", "Thriller"], "score": 3.23807},
    {"item_id": 2571, "title": "Matrix, The (1999)", "genres": ["Action", "Sci-Fi", "Thriller"], "score": 3.11064},
    {"item_id": 2761, "title": "Iron Giant, The (1999)", "genres": ["Adventure", "Animation", "Children", "Drama", "Sci-Fi"], "score": 2.92792},
    {"item_id": 1198, "title": "Raiders of the Lost Ark (...) (1981)", "genres": ["Action", "Adventure"], "score": 2.91639}]}]}
```

The first call took 0.89 seconds, which includes loading the model. Repeating the same request took 24 ms and returned `"from_cache": true`.

---

## Evaluation results

### Part 1: classification on the labelled sample (147 products)

The setup was as follows:

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`, run locally on CPU with greedy decoding.
- **Shortlist:** 8 candidate categories, chosen by MiniLM embedding similarity.
- **Taxonomy:** the seed has 34 categories (24 leaves). They are a subset of the Shopify open product taxonomy, with descriptions written for this project.
- **Products:** 147 synthetic products with known labels. 122 have a category in the seed, and 25 deliberately have none: pet supplies, smart watches, pickleball, and one prompt-injection item.
- **Cost:** 170 classification calls, 83k input tokens, 7.2k output tokens, a median of 11 seconds per call, and $0 because the model ran locally.
- **Calibration re-run:** 294 more classification calls (both versions, all products; 71 served from the cache), with about 109k input tokens and 9.5k output tokens counted.

Version 2 was measured twice. "After apply" is what the release flow produces: only the 25 products affected by the change set are re-classified, and the rest keep their version 1 answers. "Full re-run" classifies all 147 products again against version 2. In the full re-run the shortlist changes for some unaffected products too, because Pet Supplies is now a candidate and Sneakers is gone, and 10 answers changed.

| Metric | Version 1 (seed) | Version 2, after apply | Version 2, full re-run |
| --- | ---: | ---: | ---: |
| Accuracy on labelled products | 84.4% | 85.2% | 82.0% |
| Parent-level accuracy | 95.1% | 95.1% | 91.0% |
| Top-level accuracy | 95.1% | 95.1% | 91.8% |
| Gap products left unplaced | 11 / 25 | 2 / 25 | 2 / 25 |
| Gap products placed in a newly approved category | 0 / 25 | 9 / 25 | 11 / 25 |
| Gap products forced into an existing category | 14 / 25 | 14 / 25 | 12 / 25 |

**Confidence calibration.** At first, confidence was the number the model wrote in its JSON answer. The 1.5B model writes 1.0 almost every time. The classifier now uses the model's own probability for the candidate number it chose: the product of the token probabilities of those digits, read from the generation scores (`classifier.confidence_source: token_probability`). The answers do not change, because decoding is still greedy. Only the confidence changes. The written value is still stored as `model_stated_confidence`, and each report shows both. The comparison below is on the same answers:

| Labelled products | Written confidence: mean / ECE / Brier | Token probability: mean / ECE / Brier |
| --- | ---: | ---: |
| Version 1 | 1.000 / 0.156 / 0.156 | 0.908 / 0.099 / 0.101 |
| Version 2, full re-run | 0.999 / 0.179 / 0.178 | 0.927 / 0.114 / 0.119 |

ECE uses 10 bins. In version 1, the 100 answers with token probability of 0.9 or more were 95% correct, and the 22 answers below 0.9 were 36% correct. The calibration is still not perfect: the bins between 0.3 and 0.9 hold only a few products each, and the model stays overconfident. Token probabilities come from the local Transformers provider. OpenAI-compatible servers return them when they support `logprobs`. The Anthropic API does not return them, so with that provider the classifier falls back to the written confidence.

The full reports are in `artifacts/reports/classification/`: `v0001.md`, `v0002.md` and `reclassification_v0001_to_v0002.md`. These are generated files and are not committed.

**What the improvement loop found.** The loop ran on version 1's results and found 6 issues:

- **Structural issues:** "Athletic Shoes" and "Sneakers" overlap (description similarity 0.65), and "Tableware" and "Cycling" have vague descriptions.
- **Product-driven issues:** three clusters of unplaced products (dog chew toys, dog leashes and cat litter), and "Cookware & Bakeware" looks too broad, with 15 products in 3 groups.

The LLM wrote 9 proposals, and the judge filtered out 4 of them. **The review below was a demo review done by Claude, not by you.** It is recorded in the change set with reviewer `claude-demo-review`.

- **Approved:** merge Sneakers into Athletic Shoes, and add a top-level "Pet Supplies" category.
- **Rejected:** two narrow top-level categories ("Pet Toys" and "Reflective Dog Leashes"). Also rejected: a split of Cookware into children that included "Air Fryers". The real problem there is that appliances were misclassified into Cookware.

**Applying the change set.** This created version 2. 25 affected products were re-classified, 17 changed category, and 9 previously unplaced pet products moved into Pet Supplies. One side effect is a measured regression: 2 canvas sneakers moved to Sandals after the merge.

**Honest reading of these numbers:**

- The improvement loop above was run while confidence still came from the written value (always about 1.0). So its "low confidence" signal added almost nothing, and only explicit "no category" answers revealed gaps. The loop was not run again with token-probability confidence.
- The full re-run of version 2 is 2.4 points less accurate than version 1. Re-classifying only the affected products hid this. The drop comes from shortlist changes after the merge, and it shows that a release should be checked with a full re-run as well.
- 14 of 25 gap products were still forced into a wrong existing category. Smart watches went to Watches, pickleball gear went to Tennis, and Kitchen Appliances were often put in Cookware. The loop cannot see a gap the classifier hides.
- The judge gave a score of 0.0 to sensible description fixes for "Tableware" and "Cycling". With this model the judge is unreliable.
- The sample is small, synthetic, and built with known flaws. Treat these numbers as a check that the pipeline works end to end, not as a benchmark. A stronger model is a one-line config change.

### Part 2: MovieLens latest-small, time-based split

The setup was as follows:

- **Data:** 100,836 ratings and 9,742 movies. The split is by global timestamp: 80% train, 10% validation, 10% test.
- **Examples:** each positive rating (4.0 or higher) whose history comes strictly before it becomes one example, keeping each user's 20 most recent. That gives 9,296 train, 987 validation and 1,298 test examples, from 72 test users.
- **Scoring:** every model scores all 9,742 items, and items the user has already rated are removed from the ranking.
- **GenRec-style model:** a frozen `all-MiniLM-L6-v2` with mean pooling, item embeddings initialized from item text, full-softmax loss weighted by rating, and learning rate 1e-3. Early stopping picked epoch 3 of 7 (validation MRR 0.0486). Training the head took about 5 seconds per epoch after encoding the text once.
- **Run:** one seed (42) and one run, with no confidence intervals.

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR | Coverage@10 | Diversity@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.0562 | 0.0794 | 0.0317 | 0.0374 | 0.0300 | 0.0086 | 0.789 |
| Item co-occurrence | 0.0686 | 0.1032 | 0.0371 | 0.0459 | 0.0349 | 0.0188 | 0.792 |
| LightGBM, 5 hand-made features | 0.0770 | 0.1233 | 0.0407 | 0.0521 | 0.0355 | 0.0422 | 0.791 |
| **GenRec-style (text + catalog head)** | **0.0940** | **0.1410** | **0.0553** | **0.0671** | **0.0514** | **0.0720** | 0.704 |

Results for the cold-start segments:

| Segment | Model | Recall@10 | MRR |
| --- | --- | ---: | ---: |
| New users (3 or fewer past ratings, 29 examples) | Popularity | 0.517 | 0.203 |
| | LightGBM | 0.414 | 0.279 |
| | GenRec-style | 0.448 | 0.316 |
| New items (target unseen in training, 307 examples) | All three baselines | 0.000 | 0.0001 |
| | GenRec-style | 0.013 | 0.0052 |

How to read these results:

- The GenRec-style model beats the three baselines on recall, NDCG, MRR and coverage in this single run.
- Its top-10 lists are less diverse by genre: 0.704 against about 0.79.
- On new items it is the only model that can recommend them at all, because their embeddings start from their text. Its absolute score there is still low.
- The new-user segment has only 29 examples, so differences there are noisy.

The full report is at `artifacts/reports/recommender/model_comparison.md`.

---

## Assumptions and differences from the original systems

The sources leave many details out. The choices below are ours, not facts about Shopify or Netflix.

**Shopify (taxonomy)**

| Topic | What the source says | What we did |
| --- | --- | --- |
| Models | No LLM or VLM is named, and no sizes are given | A provider-neutral client. The default is local `Qwen2.5-1.5B-Instruct`, chosen to run on modest hardware |
| Classification method | Earlier work used Vision Language Models; no details here | Text only. `image_url` is accepted but not fetched. `image_text` (a caption or alt text) is used |
| Taxonomy | More than 10,000 categories and 2,000 attributes | 34 categories from the Shopify open taxonomy, with our own descriptions. No attributes |
| Agents | Structural agent, product-driven agent, synthesis, equivalence detection, domain-specific AI judges | Deterministic analyzers (text similarity, clustering, runner-up confusion) plus one LLM call per finding, simple synthesis and de-duplication, and one general judge. No equivalence detection and no per-domain judges |
| Human review, versioning | Not described | Pending change sets, a review for each proposal, immutable versions, a pointer-based rollback, and a JSONL change log |
| Evaluation | No accuracy metrics given | Our own labelled synthetic sample and metrics |

**Netflix GenRec (recommender)**

| Topic | What the paper says | What we did |
| --- | --- | --- |
| Backbone | In-house, decoder-only LLM of about 1B to 10B parameters (Phase 1 adapted to Netflix data) | A small open encoder (`all-MiniLM-L6-v2`, 22M), frozen by default. The model name and pooling (`mean`, `first_token`, `last_token`) are config values, so a decoder model can be used |
| Pooling position, d, form of φ | Not stated | Mean pooling, d = encoder size, a linear projection, cosine against item embeddings × a learned temperature, plus a per-item bias |
| Item representation | Learned item embeddings e_i | Learned embeddings, initialized from encoded item text (title, year, genres) |
| Loss | α·ranking + β·language + γ·misc, with reward-weighted cross-entropy | Ranking cross-entropy only (full or sampled softmax), weighted by rating/5. No language-modelling loss and no reward models |
| Verbalization | Context, profile, history, item details, task. Curated: recent items in full, older ones summarized. The template is not published | A versioned Jinja template in the same order: context, recent items in full, older history summarized by liked genres, then the task |
| Context signals | Surface, time, device, locale | Time of day and weekday from the timestamp (UTC). Device is used when the data has it: MovieLens does not, and the synthetic sample does. No surface or locale |
| Data, splits | Hundreds of billions of events; splits not stated | MovieLens latest-small with a global time split |
| Serving | vLLM, prefill only, KV and prefix caching | PyTorch on CPU, batched encoding, an LRU cache of user vectors, and one matrix product per batch |
| Baseline | A mature production ranker with thousands of features | Popularity, item co-occurrence, and a LightGBM LambdaRank on 5 features |

---

## Security and production notes

- **Secrets:** no secrets are stored in the repository. `.env` is ignored by git, and API keys are `SecretStr` values read only from the environment.
- **Size limits:** limits apply at three levels. The HTTP body is capped at 64 KB. Schema limits cover titles, descriptions, attributes and history length. Text placed in prompts is truncated further.
- **Prompt injection:** product text is cleaned of control characters and of our own delimiter markers, wrapped in a delimited data block, and checked against phrases that look like instructions (which are flagged). The model can only answer with a number from the shortlist, which the code maps back to a real category ID. Measured result: of the 3 injection products, one was classified correctly, one became "no category", and the dog bed stayed unplaced (correct, since it has no seed category). None followed the injected instruction.
- **LLM calls:** each call is retried with exponential backoff (honouring Retry-After), limited by timeouts and a client-side rate limit, and cached on disk in SQLite. Tokens and cost are written to `artifacts/llm_usage.jsonl`. If a call fails, the classifier returns a `fallback` result with zero confidence.
- **Reproducibility:** dependency versions are pinned, the seed is fixed (`random_seed`), decoding is greedy, and the generators and splits are deterministic.

## Known limitations

- The local 1.5B LLM is weak. Even with token-probability confidence it stays overconfident, it confuses close categories, and its judge scores are unreliable. Classification takes about 11 seconds per product on 4 CPU cores.
- The API has no authentication or roles. Anyone who can reach it can approve and apply changes, so put it behind your own auth before real use.
- The file-based store suits one service instance. It uses in-process locks only, so several replicas would need a database.
- Applying a change set re-classifies affected products synchronously, which can take minutes with a local model.
- Recommender results come from one seed and one run on a small dataset, with no confidence intervals. The encoder is frozen; fine-tuning it (`fine_tune_text_encoder: true`) is implemented but was not run, because it is too slow on CPU.
- The time of day is computed in UTC, because MovieLens timestamps have no timezone.
- The Docker image was built and run here (2.35 GB on disk, mostly PyTorch). `/health` returned ok with taxonomy version 2, the container health check reported healthy, and a 70 KB body got a 413. A classification call inside the container was not tested, because the image does not bundle the model weights.

## What is left for later

- Run Part 1 with a stronger model and re-measure. Fit a post-hoc calibrator (for example, temperature or isotonic scaling) on a held-out labelled set, which this sample is too small for. Re-run the improvement loop with token-probability confidence.
- Add attribute-level proposals and equivalence detection (as in the Shopify post), and domain-specific judges.
- Let reviewers edit a proposal before approving it.
- Run several seeds with confidence intervals, fine-tune the encoder on a GPU, and evaluate on a larger dataset.
- Add authentication, a database-backed store, and background jobs for re-classification.

## Data and licences

- **Seed taxonomy:** a subset of the [Shopify product taxonomy](https://github.com/Shopify/product-taxonomy) (MIT licence). The category IDs and names are Shopify's; the descriptions are ours.
- **Labelled products:** synthetic, made by `scripts/generate_sample_products.py` from `configs/sample_product_types.yaml`. The brands are fictional.
- **MovieLens:** [MovieLens latest-small](https://grouplens.org/datasets/movielens/) from GroupLens. Its licence allows research use but does not grant redistribution, so it is downloaded by script and not committed. If you publish results, cite F. Maxwell Harper and Joseph A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS 5(4), 2015.
- **Synthetic watch history:** `data/sample/movielens/` is synthetic data in MovieLens format, used by the tests.
