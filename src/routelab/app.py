"""FastAPI application factory.

Run with:  uvicorn routelab.app:create_app --factory
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from routelab import __version__, api, web
from routelab.bundle import load_bundle
from routelab.errors import install_error_handlers
from routelab.service import RouteLabService
from routelab.settings import Settings
from routelab.store import TicketStore


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fail fast: without a model there is nothing useful to serve yet.
        bundle = load_bundle(settings.model_dir)
        store = TicketStore(settings.db_path)
        store.migrate()
        app.state.service = RouteLabService(bundle, store, settings)
        yield

    app = FastAPI(
        title="RouteLab",
        version=__version__,
        summary="Classify banking support messages and store the result.",
        lifespan=lifespan,
    )
    install_error_handlers(app)
    app.include_router(api.health_router)
    app.include_router(api.router)
    app.include_router(web.router)
    app.mount("/static", StaticFiles(directory=web.STATIC_DIR), name="static")
    return app
