"""Integration tests for the HTTP API with a mocked LLM and a tiny recommender."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from catalog_ml.api.app import create_app
from catalog_ml.common.config import Settings
from catalog_ml.common.llm import LLMClient
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.improvement.workflow import TaxonomyWorkflow
from catalog_ml.recommender.workflow import RecommenderWorkflow
from tests.conftest import hashing_encode


@dataclass
class APITestContext:
    client: TestClient
    workflow: TaxonomyWorkflow


@pytest.fixture
def api_context(recommender_test_settings: Settings, prompts_directory: Path, scripted_llm_client: LLMClient) -> APITestContext:
    workflow = TaxonomyWorkflow(recommender_test_settings, llm_client=scripted_llm_client, encode_texts=hashing_encode, prompt_library=PromptLibrary(prompts_directory))
    recommender_workflow = RecommenderWorkflow(recommender_test_settings)
    recommender_workflow.train()
    app = create_app(recommender_test_settings, taxonomy_workflow=workflow, load_recommendation_service=recommender_workflow.load_service)
    return APITestContext(client=TestClient(app), workflow=workflow)


@pytest.fixture
def api_client(api_context: APITestContext) -> TestClient:
    return api_context.client


def test_health(api_client: TestClient) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["active_taxonomy_version"] == 1


def test_classify_returns_validated_results(api_client: TestClient) -> None:
    body = {"products": [{"product_id": "p1", "title": "Cast Iron Skillet", "description": "Frying pan"}, {"product_id": "p2", "title": "Rubber dog chew toy"}]}
    response = api_client.post("/v1/classify", json=body)
    assert response.status_code == 200
    results = response.json()["results"]
    assert [result["product_id"] for result in results] == ["p1", "p2"]
    assert all(result["status"] in {"classified", "no_matching_category", "fallback"} for result in results)


def test_classify_rejects_invalid_input(api_client: TestClient) -> None:
    assert api_client.post("/v1/classify", json={"products": []}).status_code == 422
    assert api_client.post("/v1/classify", json={"products": [{"product_id": "bad id", "title": "x"}]}).status_code == 422


def test_oversized_request_is_rejected(api_client: TestClient) -> None:
    huge_description = "x" * 70_000
    response = api_client.post("/v1/classify", json={"products": [{"product_id": "p1", "title": "t", "description": huge_description}]})
    assert response.status_code == 413


def test_proposals_require_classifications_first(api_client: TestClient) -> None:
    response = api_client.post("/v1/taxonomy/proposals")
    assert response.status_code == 409
    assert "classification" in response.json()["detail"].lower()


def test_review_apply_and_rollback_flow(api_context: APITestContext) -> None:
    client = api_context.client
    api_context.workflow.classify_labeled_products()

    change_set = client.post("/v1/taxonomy/proposals").json()
    assert change_set["status"] == "pending_review" and change_set["proposals"]
    change_set_id = change_set["change_set_id"]
    early_apply = client.post(f"/v1/taxonomy/change-sets/{change_set_id}/apply", json={"reviewer": "dana"})
    assert early_apply.status_code == 409, "cannot release before every proposal is reviewed"

    for proposal in change_set["proposals"]:
        decision = {"approve": True, "reviewer": "dana", "note": "looks right"}
        review = client.post(f"/v1/taxonomy/change-sets/{change_set_id}/proposals/{proposal['proposal_id']}/review", json=decision)
        assert review.status_code == 200
    applied = client.post(f"/v1/taxonomy/change-sets/{change_set_id}/apply", json={"reviewer": "dana"})
    assert applied.status_code == 200
    assert applied.json()["new_version_number"] == 2
    assert client.get("/v1/taxonomy").json()["version_number"] == 2

    rollback = client.post("/v1/taxonomy/rollback", json={"target_version_number": 1, "reviewer": "dana", "reason": "test"})
    assert rollback.status_code == 200
    assert [entry["event"] for entry in client.get("/v1/taxonomy/changelog").json()] == ["created", "applied_change_set", "rolled_back"]


def test_reviewer_name_is_validated(api_client: TestClient) -> None:
    response = api_client.post("/v1/taxonomy/rollback", json={"target_version_number": 1, "reviewer": "<script>", "reason": "x"})
    assert response.status_code == 422


def test_unknown_resources_return_not_found(api_client: TestClient) -> None:
    assert api_client.get("/v1/taxonomy/change-sets/cs-doesnotexist").status_code == 404
    assert api_client.get("/v1/taxonomy/versions/99").status_code == 404


def test_recommendations_endpoint_batches_requests(api_client: TestClient) -> None:
    body = {
        "requests": [
            {"history": [{"item_id": 1, "timestamp": 1600000000, "rating": 5.0}], "context": {"timestamp": 1600100000, "device": "tv"}, "top_n": 4},
            {"history": [], "context": {"timestamp": 1600100000}, "top_n": 2},
        ]
    }
    response = api_client.post("/v1/recommendations", json=body)
    assert response.status_code == 200
    responses = response.json()["responses"]
    assert [len(item["items"]) for item in responses] == [4, 2]
    assert api_client.get("/health").json()["recommender_loaded"] is True


def test_catalog_items_can_be_searched_and_looked_up_by_id(api_client: TestClient) -> None:
    search = api_client.get("/v1/catalog/items", params={"query": "velvet", "limit": 3})
    assert search.status_code == 200
    assert len(search.json()) == 3
    assert all("velvet" in item["title"].lower() for item in search.json())

    lookup = api_client.get("/v1/catalog/items", params={"item_id": [3, 1, 999_999]})
    assert [item["item_id"] for item in lookup.json()] == [3, 1]
    assert api_client.get("/v1/catalog/items", params={"limit": 1000}).status_code == 422


def test_missing_recommender_data_returns_service_unavailable(test_settings: Settings, prompts_directory: Path, scripted_llm_client: LLMClient) -> None:
    test_settings.recommender.movies_path = Path("does/not/exist.csv")
    workflow = TaxonomyWorkflow(test_settings, llm_client=scripted_llm_client, encode_texts=hashing_encode, prompt_library=PromptLibrary(prompts_directory))
    client = TestClient(create_app(test_settings, taxonomy_workflow=workflow))
    response = client.get("/v1/catalog/items")
    assert response.status_code == 503
    assert "exist.csv" in response.json()["detail"]


def test_web_interface_and_its_assets_are_served(api_client: TestClient) -> None:
    page = api_client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    asset_paths = re.findall(r'(?:src|href)="(ui/[^"]+)"', page.text)
    assert asset_paths
    assert all(api_client.get(f"/{asset_path}").status_code == 200 for asset_path in asset_paths)
