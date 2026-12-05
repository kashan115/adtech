from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from adtech_lab.common import positive
from adtech_lab.data import Record, synthetic_records

LOGGER = logging.getLogger(__name__)


class PredictorProtocol(Protocol):
    version: str

    def predict(self, records: list[Record]) -> np.ndarray: ...


@dataclass(frozen=True)
class ServiceSettings:
    checkpoint: str | None = None
    device: str = "cpu"
    threads: int = 1
    max_queue: int = 32
    timeout_ms: float = 1000
    delay_ms: float = 0
    fail_every: int = 0

    def __post_init__(self) -> None:
        if self.threads < 1 or self.max_queue < 1 or self.fail_every < 0:
            raise ValueError("threads/max_queue must be positive; fail_every cannot be negative")
        positive(self.timeout_ms, "timeout_ms")
        positive(self.delay_ms, "delay_ms", allow_zero=True)


@dataclass
class WorkItem:
    records: list[Record]
    enqueued: float
    future: asyncio.Future


class OverloadedError(RuntimeError):
    pass


class UnavailableError(RuntimeError):
    pass


class DeadlineError(TimeoutError):
    pass


class InferenceEngine:
    def __init__(self, predictor: PredictorProtocol, settings: ServiceSettings) -> None:
        self.predictor = predictor
        self.settings = settings
        self.queue: asyncio.Queue[WorkItem] = asyncio.Queue(maxsize=settings.max_queue)
        self.task: asyncio.Task | None = None
        self.current: WorkItem | None = None
        self.received = self.completed = self.errors = self.rejected = self.timeouts = 0
        self.max_observed_queue = 0
        self.started_jobs = 0
        self.running = False

    @property
    def ready(self) -> bool:
        return self.running and self.task is not None and not self.task.done()

    async def start(self) -> None:
        self.running = True
        self.task = asyncio.create_task(self._run())
        self.task.add_done_callback(self._worker_finished)

    def _worker_finished(self, task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is not None:
            self.running = False
            error = task.exception()
            LOGGER.error("Inference worker stopped unexpectedly", exc_info=error)

    async def close(self) -> None:
        self.running = False
        if self.current is not None and not self.current.future.done():
            self.current.future.set_exception(UnavailableError("Server is shutting down"))
        if self.task is not None:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        while not self.queue.empty():
            item = self.queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(UnavailableError("Server is shutting down"))
            self.queue.task_done()

    async def submit(self, records: list[Record]) -> dict:
        if not 1 <= len(records) <= 64:
            raise ValueError("A request batch must contain between 1 and 64 records")
        if not self.ready:
            raise UnavailableError("Inference worker is not ready")
        self.received += 1
        future = asyncio.get_running_loop().create_future()
        item = WorkItem(records, time.perf_counter(), future)
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull as error:
            self.rejected += 1
            raise OverloadedError("Inference queue is full") from error
        self.max_observed_queue = max(self.max_observed_queue, self.queue.qsize())
        try:
            return await asyncio.wait_for(
                asyncio.shield(future), timeout=self.settings.timeout_ms / 1000
            )
        except TimeoutError as error:
            self.timeouts += 1
            future.cancel()
            raise DeadlineError("Inference deadline exceeded") from error
        except asyncio.CancelledError:
            future.cancel()
            raise

    async def _run(self) -> None:
        while True:
            item = await self.queue.get()
            self.current = item
            try:
                if item.future.done():
                    continue
                started = time.perf_counter()
                self.started_jobs += 1
                if self.settings.delay_ms:
                    await asyncio.sleep(self.settings.delay_ms / 1000)
                if self.settings.fail_every and self.started_jobs % self.settings.fail_every == 0:
                    raise RuntimeError("Injected inference failure (lab experiment)")
                probabilities = await asyncio.to_thread(self.predictor.predict, item.records)
                values = np.asarray(probabilities)
                if (
                    values.shape != (len(item.records),)
                    or not np.isfinite(values).all()
                    or ((values < 0) | (values > 1)).any()
                ):
                    raise ValueError("Model produced invalid probabilities")
                self.completed += 1
                if not item.future.done():
                    item.future.set_result(
                        {
                            "probabilities": values.tolist(),
                            "model_version": self.predictor.version,
                            "queue_ms": (started - item.enqueued) * 1000,
                            "service_ms": (time.perf_counter() - started) * 1000,
                        }
                    )
            except (RuntimeError, ValueError) as error:
                self.errors += 1
                LOGGER.exception("Inference request failed")
                if not item.future.done():
                    item.future.set_exception(UnavailableError(str(error)))
            finally:
                self.current = None
                self.queue.task_done()

    def metrics(self) -> dict:
        return {
            "pid": os.getpid(),
            "ready": self.ready,
            "device": self.settings.device,
            "model_version": self.predictor.version,
            "received_requests": self.received,
            "completed_inferences": self.completed,
            "inference_errors": self.errors,
            "queue_rejections": self.rejected,
            "deadline_timeouts": self.timeouts,
            "queue_depth": self.queue.qsize(),
            "queue_capacity": self.settings.max_queue,
            "lifetime_max_queue_depth": self.max_observed_queue,
            "inflight": int(self.current is not None),
        }


class RecordInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    dense: list[float] = Field(min_length=13, max_length=13)
    categorical: list[str | None] = Field(min_length=26, max_length=26)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[RecordInput] = Field(min_length=1, max_length=64)


def create_app(
    settings: ServiceSettings | None = None, predictor: PredictorProtocol | None = None
) -> FastAPI:
    settings = settings or ServiceSettings(checkpoint=os.environ.get("ADLAB_CHECKPOINT"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loaded = predictor
        if loaded is None:
            if not settings.checkpoint:
                raise ValueError(
                    "Provide --checkpoint or ADLAB_CHECKPOINT; random weights are not served"
                )
            import torch

            from adtech_lab.models import Predictor

            torch.set_num_threads(settings.threads)
            loaded = Predictor(settings.checkpoint, settings.device)
        await asyncio.to_thread(loaded.predict, synthetic_records(1))
        engine = InferenceEngine(loaded, settings)
        app.state.engine = engine
        await engine.start()
        try:
            yield
        finally:
            await engine.close()

    app = FastAPI(title="AdTech lab inference (local only)", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "alive", "pid": os.getpid()}

    @app.get("/ready")
    async def ready() -> dict:
        if not app.state.engine.ready:
            raise HTTPException(503, "Inference worker is unavailable")
        return {"status": "ready", "pid": os.getpid()}

    @app.get("/metrics")
    async def metrics() -> dict:
        return app.state.engine.metrics()

    @app.post("/predict")
    async def predict(request: PredictRequest) -> dict:
        records = [Record(record.dense, record.categorical) for record in request.records]
        try:
            return await app.state.engine.submit(records)
        except OverloadedError as error:
            raise HTTPException(429, str(error), headers={"Retry-After": "1"}) from error
        except DeadlineError as error:
            raise HTTPException(504, str(error)) from error
        except UnavailableError as error:
            raise HTTPException(503, str(error)) from error

    return app
