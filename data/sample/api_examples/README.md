# Sample API requests

Ready-made inputs for trying the running API (`make serve`, or the Docker image).

- `classify_request.json`: 8 products. Five have a clear category, one is a dog harness (Pet Supplies exists only from taxonomy version 2), one is a pickleball paddle (no pickleball category exists, so "no category" or a near miss is expected), and one has a prompt-injection sentence in its description.
- `recommendations_request.json`: 4 MovieLens viewers (an animation fan, a horror fan, a romantic-comedy fan, and a new viewer with no history). Item IDs are MovieLens `movieId`s, so the server must load the MovieLens checkpoint.

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/v1/classify -H 'content-type: application/json' -d @data/sample/api_examples/classify_request.json
curl -s -X POST localhost:8000/v1/recommendations -H 'content-type: application/json' -d @data/sample/api_examples/recommendations_request.json
```

`classify_response_example.json` and `recommendations_response_example.json` are real responses captured on 22 December 2026 from taxonomy version 2 (local `Qwen/Qwen2.5-1.5B-Instruct` on 4 CPU cores, about 13 seconds per product) and the MovieLens checkpoint. In that run, the dog harness came back as "no matching category" even though Pet Supplies exists, and the pickleball paddle was forced into Tennis. Both are known weaknesses of the small model.
