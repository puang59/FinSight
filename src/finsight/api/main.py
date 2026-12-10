"""FinSight FastAPI service: /query (+SSE stream), /retrieve, /documents, page images, feedback."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.responses import StreamingResponse

from finsight import __version__
from finsight.api.deps import AppState, build_state
from finsight.api.logging_utils import append_jsonl, query_log_record, setup_json_logging
from finsight.api.schemas import (
    Candidate,
    Citation,
    DocumentInfo,
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    RetrievalDebug,
    RetrieveResponse,
)
from finsight.config import get_config
from finsight.generation.answer import AnswerResult, AnswerSettings
from finsight.generation.guardrails import InputError, abstention_message, check_input
from finsight.generation.providers import ProviderError
from finsight.retrieval.retriever import RetrievalResult
from finsight.retrieval.types import ScoredChunk

log = logging.getLogger("finsight.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load models/indexes once; tests may pre-populate app.state.fs."""
    if getattr(app.state, "fs", None) is None:  # pragma: no cover - real startup
        cfg = get_config()
        setup_json_logging(cfg.env.log_level)
        app.state.fs = await run_in_threadpool(build_state, cfg)
    yield


def create_app() -> FastAPI:
    """App factory."""
    cfg = get_config()
    app = FastAPI(
        title="FinSight API",
        version=__version__,
        description="Grounded Q&A over financial documents: hybrid retrieval, cited answers, "
        "abstention and numeric guardrails.",
        lifespan=lifespan,
    )
    origins = [o.strip() for o in cfg.env.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware, allow_origins=origins or ["*"], allow_methods=["*"], allow_headers=["*"]
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # noqa: ANN001, ANN202
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t) * 1000
        response.headers["X-Request-ID"] = rid
        response.headers["X-Response-Time-ms"] = f"{ms:.1f}"
        log.info(
            "request",
            extra={
                "fields": {
                    "request_id": rid,
                    "endpoint": request.url.path,
                    "status": response.status_code,
                    "latency_ms": round(ms, 1),
                }
            },
        )
        return response

    _routes(app)
    return app


# ------------------------------------------------------------------------ helpers
def get_state(request: Request) -> AppState:
    """Dependency: the loaded AppState (503 until ready)."""
    st: AppState | None = getattr(request.app.state, "fs", None)
    if st is None or not st.ready:
        raise HTTPException(503, "service is starting up")
    return st


def rate_limit(request: Request, st: AppState = Depends(get_state)) -> None:
    """Per-IP limit for LLM/retrieval endpoints."""
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown"
    )
    if not st.limiter.allow(ip):
        raise HTTPException(429, "rate limit exceeded; try again in a minute")


def _candidate(sc: ScoredChunk) -> Candidate:
    c, e = sc.chunk, sc.extra
    return Candidate(
        chunk_id=c["chunk_id"],
        doc_id=c["doc_id"],
        title=c["title"],
        page_start=c["page_start"],
        page_end=c["page_end"],
        chunk_type=c.get("chunk_type", "text"),
        rank=sc.rank,
        score=round(sc.score, 6),
        dense_rank=e.get("dense_rank") if sc.source != "dense" else float(sc.rank),
        bm25_rank=e.get("bm25_rank") if sc.source != "bm25" else float(sc.rank),
        rrf_score=e.get("rrf_score", sc.score if sc.source == "rrf" else None),
        rerank_score=e.get("rerank_sigmoid"),
        preview=c.get("display_text", "")[:240],
    )


def _debug(ret: RetrievalResult) -> RetrievalDebug:
    return RetrievalDebug(
        mode=ret.mode,
        stages={k: [_candidate(s) for s in v[:30]] for k, v in ret.candidates.items()},
        latency_ms={k: round(v, 1) for k, v in ret.latency_ms.items()},
        filters_applied=ret.filters.model_dump(exclude_none=True) if ret.filters else None,
        suggested_filters=(
            ret.suggested_filters.model_dump(exclude_none=True) if ret.suggested_filters else None
        ),
        top_rerank_score=ret.top_rerank_score,
    )


def _citations(res: AnswerResult) -> list[Citation]:
    return [
        Citation(**{k: c[k] for k in ("source_id", "doc_id", "title", "page", "snippet", "score")})
        for c in res.citations
    ]


def _settings(req: QueryRequest) -> AnswerSettings:
    return AnswerSettings(mode=req.mode, top_k=req.top_k, auto_filters=req.auto_filters)


def _log_query(st: AppState, rid: str, endpoint: str, req: QueryRequest, **fields: Any) -> None:
    rec = query_log_record(rid, endpoint, req.question, st.cfg.env.log_questions, **fields)
    append_jsonl(st.cfg.path("logs/queries.jsonl"), rec)
    log.info("query", extra={"fields": rec})


def _sources_only(ret: RetrievalResult) -> list[dict[str, Any]]:
    return [
        {
            "source_id": f"S{i}",
            "doc_id": r.chunk["doc_id"],
            "title": r.chunk["title"],
            "page": r.chunk["page_start"],
            "snippet": r.chunk["display_text"][:300],
            "score": round(r.score, 4),
        }
        for i, r in enumerate(ret.results, start=1)
    ]


# ------------------------------------------------------------------------- routes
def _routes(app: FastAPI) -> None:  # noqa: C901
    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness (no model calls)."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    def ready(request: Request) -> JSONResponse:
        """Readiness: indexes loaded and models warmed up."""
        st: AppState | None = getattr(request.app.state, "fs", None)
        if st is None or not st.ready:
            return JSONResponse({"ready": False}, status_code=503)
        return JSONResponse(
            {
                "ready": True,
                "strategy": st.retriever.strategy,
                "n_chunks": len(st.retriever.bm25.chunks),
                "embedder": st.retriever.embedder.model_name,
                "reranker": st.cfg.retrieval.reranker.model,
                "llm_provider": st.llm.provider_name if st.llm else None,
                "llm_model": st.llm.model if st.llm else None,
                "llm_available": st.llm is not None,
                "llm_error": st.llm_error,
            }
        )

    @app.get("/documents", response_model=list[DocumentInfo], tags=["corpus"])
    def documents(st: AppState = Depends(get_state)) -> list[dict]:
        """The corpus manifest with page and chunk counts."""
        return st.documents

    @app.get(
        "/documents/{doc_id}/pages/{page}",
        tags=["corpus"],
        responses={200: {"content": {"image/png": {}}}},
    )
    def page_image(
        doc_id: str, page: int, zoom: float = 1.3, st: AppState = Depends(get_state)
    ) -> Response:
        """PNG of one PDF page (rendered with PyMuPDF, cached on disk)."""
        docs = st.cfg.corpus.by_id()
        if doc_id not in docs:
            raise HTTPException(404, "unknown document")
        zoom = min(max(zoom, 0.5), 2.5)
        cache = (
            st.page_cache_dir / doc_id / f"p{page}_{zoom:.1f}.png" if st.page_cache_dir else None
        )
        if cache and cache.exists():
            return Response(
                cache.read_bytes(),
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        pdf = st.cfg.path(docs[doc_id].local_path)
        if not pdf.exists() and docs[doc_id].source_url:  # pragma: no cover - network
            from finsight.ingest.download import download_document

            download_document(docs[doc_id], st.cfg)  # lazily fetch from the official URL once
        if not pdf.exists():
            raise HTTPException(404, "PDF not available on this deployment")
        import pymupdf

        with pymupdf.open(pdf) as d:
            if not 1 <= page <= d.page_count:
                raise HTTPException(404, "page out of range")
            png = d[page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(png)
        return Response(
            png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"}
        )

    @app.post(
        "/retrieve",
        response_model=RetrieveResponse,
        tags=["qa"],
        dependencies=[Depends(rate_limit)],
    )
    def retrieve(
        req: QueryRequest, request: Request, st: AppState = Depends(get_state)
    ) -> RetrieveResponse:
        """Retrieval only (no LLM call) - works without any API key."""
        rid = request.state.request_id
        ret = st.answerer.retrieve(req.question, req.filters, _settings(req))
        _log_query(
            st,
            rid,
            "/retrieve",
            req,
            mode=req.mode,
            latency_ms=ret.latency_ms,
            top_score=ret.top_rerank_score,
            n_results=len(ret.results),
        )
        return RetrieveResponse(
            request_id=rid,
            results=[_candidate(r) for r in ret.results],
            debug=_debug(ret) if req.debug else None,
        )

    @app.post(
        "/query", response_model=QueryResponse, tags=["qa"], dependencies=[Depends(rate_limit)]
    )
    def query(
        req: QueryRequest, request: Request, st: AppState = Depends(get_state)
    ) -> QueryResponse | JSONResponse:
        """Full grounded answer with validated citations and guardrail flags."""
        rid = request.state.request_id
        try:
            check_input(req.question, st.cfg.retrieval.guardrails.max_question_chars)
        except InputError as e:
            raise HTTPException(422, str(e)) from e
        ret = st.answerer.retrieve(req.question, req.filters, _settings(req))
        if st.llm is None:
            return JSONResponse(
                status_code=503,
                content={
                    "request_id": rid,
                    "detail": "LLM unavailable; retrieval-only mode",
                    "reason": st.llm_error,
                    "sources": _sources_only(ret),
                },
            )
        try:
            res = st.answerer.answer(req.question, req.filters, _settings(req), retrieval=ret)
        except ProviderError as e:
            log.error("LLM failed after retries: %s", str(e)[:200])
            return JSONResponse(
                status_code=503,
                content={
                    "request_id": rid,
                    "detail": "LLM provider failed; showing sources only",
                    "sources": _sources_only(ret),
                },
            )
        _log_query(
            st,
            rid,
            "/query",
            req,
            mode=req.mode,
            latency_ms=res.latency_ms,
            n_citations=len(res.citations),
            abstained=res.abstained,
            flags=res.flags,
            provider=res.provider,
            model=res.model,
            tokens=res.tokens,
            prompt_version=res.prompt_version,
            top_score=res.top_score,
        )
        return QueryResponse(
            request_id=rid,
            answer=res.answer,
            abstained=res.abstained,
            citations=_citations(res),
            flags=res.flags,
            warnings=res.warnings,
            latency_ms={k: round(v, 1) for k, v in res.latency_ms.items()},
            tokens=res.tokens,
            est_cost_usd=res.est_cost_usd,
            model=res.model,
            prompt_version=res.prompt_version,
            debug=_debug(ret) if req.debug else None,
        )

    @app.post("/query/stream", tags=["qa"], dependencies=[Depends(rate_limit)])
    def query_stream(
        req: QueryRequest, request: Request, st: AppState = Depends(get_state)
    ) -> StreamingResponse:
        """SSE: `retrieval` (sources) -> `token`* -> `done` (citations, flags, latency)."""
        rid = request.state.request_id
        try:
            check_input(req.question, st.cfg.retrieval.guardrails.max_question_chars)
        except InputError as e:
            raise HTTPException(422, str(e)) from e

        def sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"

        def gen() -> Iterator[str]:
            t0 = time.perf_counter()
            settings = _settings(req)
            ret = st.answerer.retrieve(req.question, req.filters, settings)
            yield sse(
                "retrieval",
                {
                    "request_id": rid,
                    "sources": _sources_only(ret),
                    "debug": _debug(ret).model_dump() if req.debug else None,
                },
            )
            latency = {
                "retrieve": sum(
                    v for k, v in ret.latency_ms.items() if k in ("dense", "bm25", "fusion")
                ),
                "rerank": ret.latency_ms.get("rerank", 0.0),
            }
            if st.llm is None:
                yield sse(
                    "error",
                    {"detail": "LLM unavailable; retrieval-only mode", "reason": st.llm_error},
                )
                return
            system, user, _, abstain = st.answerer.prepare(req.question, ret, settings)
            if abstain:
                latency["total"] = (time.perf_counter() - t0) * 1000
                yield sse(
                    "done",
                    {
                        "answer": abstention_message(
                            "The retrieved passages do not look relevant enough."
                        ),
                        "abstained": True,
                        "citations": [],
                        "flags": ["low_retrieval_confidence"],
                        "warnings": [],
                        "latency_ms": latency,
                        "model": st.llm.model,
                        "prompt_version": st.answerer.system.version,
                    },
                )
                return
            t_llm = time.perf_counter()
            parts: list[str] = []
            try:
                for delta in st.llm.stream(system, user):
                    parts.append(delta)
                    yield sse("token", {"text": delta})
            except ProviderError as e:
                yield sse("error", {"detail": "LLM provider failed", "message": str(e)[:200]})
                return
            latency["llm"] = (time.perf_counter() - t_llm) * 1000
            latency["total"] = (time.perf_counter() - t0) * 1000
            res = st.answerer.finalize_streamed(req.question, ret, "".join(parts), latency)
            _log_query(
                st,
                rid,
                "/query/stream",
                req,
                mode=req.mode,
                latency_ms=latency,
                n_citations=len(res.citations),
                abstained=res.abstained,
                flags=res.flags,
                provider=res.provider,
                model=res.model,
                prompt_version=res.prompt_version,
                top_score=res.top_score,
            )
            yield sse(
                "done",
                {
                    "answer": res.answer,
                    "abstained": res.abstained,
                    "citations": [c.model_dump() for c in _citations(res)],
                    "flags": res.flags,
                    "warnings": res.warnings,
                    "latency_ms": {k: round(v, 1) for k, v in latency.items()},
                    "model": res.model,
                    "prompt_version": res.prompt_version,
                },
            )

        return StreamingResponse(
            iterate_in_threadpool(gen()),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Request-ID": rid},
        )

    @app.post("/feedback", tags=["ops"])
    def feedback(fb: FeedbackRequest, st: AppState = Depends(get_state)) -> dict[str, str]:
        """Append 👍/👎 feedback (joined to the query log by request_id)."""
        append_jsonl(
            st.cfg.path("logs/feedback.jsonl"),
            {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), **fb.model_dump()},
        )
        return {"status": "recorded"}

    @app.post("/ingest", tags=["admin"])
    async def ingest(
        file: UploadFile,
        x_admin_token: str | None = Header(None),
        st: AppState = Depends(get_state),
    ) -> dict[str, Any]:  # pragma: no cover
        """Admin-only incremental ingest (disabled unless ADMIN_TOKEN is set)."""
        token = st.cfg.env.admin_token
        if not token:
            raise HTTPException(404, "ingest is disabled on this deployment")
        if x_admin_token != token:
            raise HTTPException(401, "invalid admin token")
        raise HTTPException(501, "incremental ingest is not implemented in the public demo")


app = create_app()
