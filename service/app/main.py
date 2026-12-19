from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import auth, predictions, status
from app.core.config import Settings, get_settings
from app.db.session import Database
from app.services.inference import Predictor


def create_app(settings: Settings | None = None, predictor: Predictor | None = None) -> FastAPI:
    config = settings if settings is not None else get_settings()

    def load_predictor() -> Predictor | None:
        if predictor is not None:
            return predictor
        if config.model_weights_path is None and config.yunet_model_path is None:
            return None
        if config.model_weights_path is None or config.yunet_model_path is None:
            raise RuntimeError("Set MODEL_WEIGHTS_PATH and YUNET_MODEL_PATH together")
        from app.services.face_crop import FaceCropper
        from app.services.resnet import ResNetPredictor

        return ResNetPredictor(
            config.model_weights_path,
            FaceCropper(config.yunet_model_path),
            cpu_threads=config.model_cpu_threads,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        database = Database(config.database_url, echo=config.database_echo)
        app.state.database = database
        try:
            app.state.predictor = load_predictor()
            yield
        finally:
            database.dispose()

    app = FastAPI(title="Deepfake image detector", version="0.1.0", lifespan=lifespan)
    app.state.settings = config
    app.state.predictor = predictor
    app.include_router(status.router)
    app.include_router(auth.router)
    app.include_router(predictions.router)
    return app


app = create_app()
