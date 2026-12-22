"""FastAPI application exposing classification, taxonomy review, and recommendations.

Run with:  uvicorn catalog_ml.api.app:create_app --factory --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from catalog_ml.api.schemas import (
    ApplyChangeSetRequest,
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    RecommendBatchRequest,
    RecommendBatchResponse,
    ReviewDecision,
    RollbackRequest,
)
from catalog_ml.common.config import Settings, get_settings
from catalog_ml.common.data_loading import DataFileError
from catalog_ml.common.logging_setup import configure_logging, get_logger
from catalog_ml.common.reproducibility import set_global_random_seed
from catalog_ml.improvement.workflow import ApplyChangeSetResult, MissingClassificationsError, TaxonomyWorkflow
from catalog_ml.recommender.catalog_search import search_catalog
from catalog_ml.recommender.data_preparation import CatalogItem
from catalog_ml.recommender.inference import RecommendationService
from catalog_ml.taxonomy.change_sets import ChangeSetError, ChangeSetNotFoundError
from catalog_ml.taxonomy.models import ChangeLogEntry, ChangeSet, ChangeSetStatus, TaxonomyVersion
from catalog_ml.taxonomy.operations import TaxonomyOperationError
from catalog_ml.taxonomy.store import TaxonomyStoreError, TaxonomyVersionNotFoundError

logger = get_logger(__name__)

WEB_INTERFACE_DIRECTORY = Path(__file__).parent / "static"
MAXIMUM_CATALOG_RESULTS = 50

RecommendationServiceLoader = Callable[[], RecommendationService]


def default_recommendation_service_loader(settings: Settings) -> RecommendationServiceLoader:
    """Load the recommender from the configured checkpoint the first time it is needed."""

    def load_service() -> RecommendationService:
        from catalog_ml.recommender.workflow import RecommenderWorkflow

        return RecommenderWorkflow(settings).load_service(settings.api.recommender_checkpoint_path)

    return load_service


class ServiceState:
    """Holds the long-lived objects the endpoints use."""

    def __init__(self, settings: Settings, taxonomy_workflow: TaxonomyWorkflow, load_recommendation_service: RecommendationServiceLoader) -> None:
        self.settings = settings
        self.taxonomy_workflow = taxonomy_workflow
        self._load_recommendation_service = load_recommendation_service
        self._recommendation_service: RecommendationService | None = None
        self._recommender_lock = threading.Lock()

    @property
    def recommender_loaded(self) -> bool:
        """Whether the recommender has been loaded."""
        return self._recommendation_service is not None

    def recommendation_service(self) -> RecommendationService:
        """Return the recommender, loading it on first use."""
        with self._recommender_lock:
            if self._recommendation_service is None:
                self._recommendation_service = self._load_recommendation_service()
            return self._recommendation_service


def register_error_handlers(app: FastAPI) -> None:
    """Turn domain errors into clear HTTP responses."""

    def error_response(status_code: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
        async def handle(request: Request, error: Exception) -> JSONResponse:
            return JSONResponse(status_code=status_code, content={"detail": str(error)})

        return handle

    app.add_exception_handler(ChangeSetNotFoundError, error_response(404))
    app.add_exception_handler(TaxonomyVersionNotFoundError, error_response(404))
    app.add_exception_handler(ChangeSetError, error_response(409))
    app.add_exception_handler(TaxonomyStoreError, error_response(409))
    app.add_exception_handler(MissingClassificationsError, error_response(409))
    app.add_exception_handler(TaxonomyOperationError, error_response(422))
    app.add_exception_handler(FileNotFoundError, error_response(503))
    app.add_exception_handler(DataFileError, error_response(503))


def register_request_size_limit(app: FastAPI, max_request_bytes: int) -> None:
    """Reject request bodies larger than the configured limit."""

    @app.middleware("http")
    async def limit_request_size(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        declared_length = request.headers.get("content-length")
        if declared_length is not None and declared_length.isdigit() and int(declared_length) > max_request_bytes:
            return JSONResponse(status_code=413, content={"detail": f"Request body is larger than {max_request_bytes} bytes."})
        body = await request.body()
        if len(body) > max_request_bytes:
            return JSONResponse(status_code=413, content={"detail": f"Request body is larger than {max_request_bytes} bytes."})
        return await call_next(request)


def register_taxonomy_routes(app: FastAPI, state: ServiceState) -> None:
    """Classification and taxonomy management endpoints."""
    workflow = state.taxonomy_workflow

    @app.post("/v1/classify", response_model=ClassifyResponse)
    def classify_products(body: ClassifyRequest) -> ClassifyResponse:
        if len(body.products) > state.settings.api.max_batch_size:
            raise HTTPException(status_code=422, detail=f"At most {state.settings.api.max_batch_size} products per request.")
        classifier = workflow.classifier_for_version()
        return ClassifyResponse(results=classifier.classify_many(body.products))

    @app.get("/v1/taxonomy", response_model=TaxonomyVersion)
    def get_active_taxonomy() -> TaxonomyVersion:
        return workflow.taxonomy_store.load_active_version()

    @app.get("/v1/taxonomy/versions", response_model=list[int])
    def list_taxonomy_versions() -> list[int]:
        return workflow.taxonomy_store.list_version_numbers()

    @app.get("/v1/taxonomy/versions/{version_number}", response_model=TaxonomyVersion)
    def get_taxonomy_version(version_number: int) -> TaxonomyVersion:
        return workflow.taxonomy_store.load_version(version_number)

    @app.get("/v1/taxonomy/changelog", response_model=list[ChangeLogEntry])
    def get_changelog() -> list[ChangeLogEntry]:
        return workflow.taxonomy_store.read_changelog()

    @app.post("/v1/taxonomy/proposals", response_model=ChangeSet)
    def create_proposals() -> ChangeSet:
        return workflow.run_improvement().change_set

    @app.get("/v1/taxonomy/change-sets", response_model=list[ChangeSet])
    def list_change_sets(status: ChangeSetStatus | None = None) -> list[ChangeSet]:
        return workflow.change_set_repository.list_change_sets(status)

    @app.get("/v1/taxonomy/change-sets/{change_set_id}", response_model=ChangeSet)
    def get_change_set(change_set_id: str) -> ChangeSet:
        return workflow.change_set_repository.load(change_set_id)

    @app.post("/v1/taxonomy/change-sets/{change_set_id}/proposals/{proposal_id}/review", response_model=ChangeSet)
    def review_proposal(change_set_id: str, proposal_id: str, decision: ReviewDecision) -> ChangeSet:
        return workflow.change_set_repository.review_proposal(change_set_id, proposal_id, decision.approve, decision.reviewer, decision.note)

    @app.post("/v1/taxonomy/change-sets/{change_set_id}/apply", response_model=ApplyChangeSetResult)
    def apply_change_set(change_set_id: str, body: ApplyChangeSetRequest) -> ApplyChangeSetResult:
        return workflow.apply_change_set(change_set_id, body.reviewer)

    @app.post("/v1/taxonomy/change-sets/{change_set_id}/discard", response_model=ChangeSet)
    def discard_change_set(change_set_id: str, body: ApplyChangeSetRequest) -> ChangeSet:
        return workflow.change_set_repository.discard(change_set_id, body.reviewer)

    @app.post("/v1/taxonomy/rollback", response_model=TaxonomyVersion)
    def rollback_taxonomy(body: RollbackRequest) -> TaxonomyVersion:
        return workflow.rollback(body.target_version_number, body.reviewer, body.reason)


def register_recommendation_routes(app: FastAPI, state: ServiceState) -> None:
    """Recommendation and catalog lookup endpoints."""

    @app.post("/v1/recommendations", response_model=RecommendBatchResponse)
    def recommend(body: RecommendBatchRequest) -> RecommendBatchResponse:
        if len(body.requests) > state.settings.api.max_batch_size:
            raise HTTPException(status_code=422, detail=f"At most {state.settings.api.max_batch_size} requests per batch.")
        return RecommendBatchResponse(responses=state.recommendation_service().recommend(body.requests))

    @app.get("/v1/catalog/items", response_model=list[CatalogItem])
    def find_catalog_items(
        query: Annotated[str, Query(max_length=200)] = "",
        item_id: Annotated[list[int] | None, Query(max_length=MAXIMUM_CATALOG_RESULTS)] = None,
        limit: Annotated[int, Query(ge=1, le=MAXIMUM_CATALOG_RESULTS)] = 8,
    ) -> list[CatalogItem]:
        """Look items up by ID, or search their titles."""
        catalog = state.recommendation_service().catalog
        if item_id:
            return [catalog[requested_id] for requested_id in item_id if requested_id in catalog]
        return search_catalog(catalog.values(), query, limit)


def register_web_interface(app: FastAPI) -> None:
    """Serve the browser interface at the root path and its assets under /ui."""

    @app.get("/", include_in_schema=False)
    def web_interface() -> FileResponse:
        return FileResponse(WEB_INTERFACE_DIRECTORY / "index.html")

    app.mount("/ui", StaticFiles(directory=WEB_INTERFACE_DIRECTORY), name="ui")


def create_app(
    settings: Settings | None = None,
    taxonomy_workflow: TaxonomyWorkflow | None = None,
    load_recommendation_service: RecommendationServiceLoader | None = None,
) -> FastAPI:
    """Build the FastAPI app. Tests inject a workflow and a recommender loader."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)
    set_global_random_seed(resolved_settings.random_seed)
    resolved_workflow = taxonomy_workflow or TaxonomyWorkflow(resolved_settings)
    resolved_workflow.initialize_taxonomy()
    state = ServiceState(resolved_settings, resolved_workflow, load_recommendation_service or default_recommendation_service_loader(resolved_settings))

    app = FastAPI(title="Catalog ML", version="0.1.0", description="LLM product classification with taxonomy improvement, and GenRec-style recommendations.")
    register_error_handlers(app)
    register_request_size_limit(app, resolved_settings.api.max_request_bytes)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            active_taxonomy_version=resolved_workflow.taxonomy_store.active_version_number(),
            recommender_loaded=state.recommender_loaded,
        )

    register_taxonomy_routes(app, state)
    register_recommendation_routes(app, state)
    register_web_interface(app)
    return app
