"""Authenticated, explicitly writable Workbench for a single local decision store."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response, StreamingResponse

from s1ops import __version__
from s1ops.contracts.snapshots import StoreError
from s1ops.contracts.store import DecisionStore
from s1ops.web.bridge import authenticated
from s1ops.web.page import page_response

MAX_UPLOAD = 64 * 1024 * 1024


async def _require_bridge(request: Request):
    if not authenticated(request.scope):
        raise HTTPException(403, "Use the authenticated container bridge")


def create_monitor(directory: Path) -> FastAPI:
    store = DecisionStore(directory)
    app = FastAPI(docs_url=None, openapi_url=None, redoc_url=None, redirect_slashes=False,
                  dependencies=[Depends(_require_bridge)])
    importing = asyncio.Lock()

    @app.exception_handler(StoreError)
    @app.exception_handler(OSError)
    async def unavailable(request: Request, exc: Exception):
        if isinstance(exc, StoreError) and exc.kind == "other_writer":
            return JSONResponse({"detail": "Python on your computer writes this store, so this page only reads it. "
                                 "Import there with DecisionStore.import_file."}, 409)
        return JSONResponse({"detail": "Store unavailable. Check disk space and retry."}, 503)

    @app.exception_handler(LookupError)
    async def unknown(request: Request, exc: LookupError):
        return JSONResponse({"detail": "Dataset or call not found"}, 404)

    @app.get("/api/monitor/datasets")
    def datasets(offset: int = Query(0, ge=0, le=2**53-1)):
        return store.datasets(offset)

    @app.get("/api/monitor/analysis")
    def analysis(dataset_id: int = Query(gt=0, le=2**53-1), seconds: int = Query(0, ge=0, le=366*86400),
                 threshold: float = Query(.8, ge=0, le=1, allow_inf_nan=False),
                 search: str = Query("", max_length=128), failed: bool = False,
                 min_ms: float | None = Query(None, ge=0, allow_inf_nan=False)):
        return store.analysis(dataset_id, seconds=seconds, threshold=threshold, search=search,
                              failed=failed, min_ms=min_ms)

    @app.get("/api/monitor/logs")
    def logs(dataset_id: int = Query(gt=0, le=2**53-1), search: str = Query("", max_length=128),
             failed: bool = False, slowest: bool = False, min_ms: float | None = Query(None, ge=0, allow_inf_nan=False),
             start: int | None = Query(None, ge=0, le=2**53-1), end: int | None = Query(None, ge=0, le=2**53-1),
             bucket: int | None = Query(None, ge=-1, le=9),
             offset: int = Query(0, ge=0, le=2**53-1), through: int | None = Query(None, ge=0, le=2**53-1)):
        if (start is None) != (end is None) or (start is not None and start >= end):
            raise HTTPException(422, "Invalid time window")
        return store.logs(dataset_id, search=search, failed=failed, min_ms=min_ms,
                          slowest=slowest, offset=offset, through=through, start=start, end=end, bucket=bucket)

    @app.get("/api/monitor/trace/{call_id}")
    def trace(call_id: int, dataset_id: int = Query(gt=0, le=2**53-1), offset: int = Query(0, ge=0, le=2**53-1)):
        if not 0 < call_id <= 2**53-1:
            raise HTTPException(404, "Call not found")
        return store.trace(dataset_id, call_id, offset=offset)

    @app.get("/")
    def index(request: Request):
        return page_response(Path(__file__).with_name("static") / "monitor.html",
                             request.headers.get("accept-encoding"), request.headers.get("if-none-match"))

    @app.get("/api/monitor")
    def metrics(offset: int = Query(0, ge=0, le=2**53 - 1), since: int | None = Query(None, ge=0),
                dataset_id: int | None = Query(None, gt=0, le=2**53-1)):
        data = store.report(offset=offset, limit=25, since=since, dataset_id=dataset_id)
        return Response(status_code=204) if data is None else {**data, "version": __version__}

    @app.post("/api/monitor/import/{format}")
    async def upload(request: Request, format: Literal["csv", "jsonl"],
                     dataset_id: int | None = Query(None, gt=0, le=2**53-1)):
        if (request.headers.getlist("content-type") != ["application/octet-stream"]
                or request.headers.get("content-encoding")):
            raise HTTPException(415, "Send an uncompressed CSV or JSONL file")
        if importing.locked():
            raise HTTPException(409, "Another import is running. Try again when it finishes.")
        async with importing:
            size = 0
            with TemporaryFile("w+b") as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "File exceeds 64 MiB. Use DecisionStore.import_file in Python.")
                    await run_in_threadpool(stream.write, chunk)
                stream.seek(0)
                try:
                    return asdict(await run_in_threadpool(store.import_stream, stream, format, dataset_id=dataset_id))
                except ValueError as error:
                    raise HTTPException(422, str(error)) from None

    @app.get("/api/monitor/report/{format}")
    def download(format: Literal["csv", "json"], dataset_id: int | None = Query(None, gt=0, le=2**53-1)):
        # Finish the snapshot before sending bytes. Slow downloads cannot hold a database lock.
        report = TemporaryFile("w+", encoding="utf-8", newline="")
        try:
            store.export_report(report, format, dataset_id=dataset_id)
            report.seek(0)
        except BaseException:
            report.close()
            raise

        def chunks():
            with report:
                while chunk := report.read(65536):
                    yield chunk

        return StreamingResponse(chunks(), media_type="text/csv" if format == "csv" else "application/json",
                                 headers={"Content-Disposition": f'attachment; filename="decision-quality.{format}"'})

    return app
