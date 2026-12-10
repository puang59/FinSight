"""FinSight Streamlit UI: chat with streaming answers, clickable citations, debug and eval tabs."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path(os.environ.get("REPORTS_DIR", ROOT / "reports"))
TIMEOUT = httpx.Timeout(120.0, connect=10.0)
EXAMPLES = [
    "What was ICICI Bank's net interest margin in fiscal 2025?",
    "How did HDFC Bank's gross NPA ratio change from FY24 to FY25?",
    "What is the maximum LTV ratio for gold loans up to ₹2.5 lakh under the RBI directions?",
    "What general provision must banks make on substandard assets?",
    "What was HDFC Bank's net interest income in FY2025?",
    "What is the minimum cooling-off period for digital loans?",
]

st.set_page_config(page_title="FinSight", page_icon="📑", layout="wide")


def _bootstrap_env() -> None:
    """Streamlit Cloud secrets -> env vars (GROQ_API_KEY etc.); never echoed."""
    try:
        for k, v in st.secrets.items():
            if isinstance(v, str | int | float | bool):
                os.environ.setdefault(k, str(v))
    except Exception:  # noqa: BLE001 - no secrets file locally
        pass


_bootstrap_env()
API_URL = os.environ.get("API_URL", "").rstrip("/")
IN_PROCESS = not API_URL


@st.cache_resource(
    show_spinner="Loading models and index (first visit after a sleep takes ~1 min)…"
)
def get_client() -> httpx.Client:
    """HTTP client for a remote API, or the same FastAPI app running in-process.

    In-process mode (no API_URL, e.g. Streamlit Community Cloud) uses the torch-free `lite`
    profile and indexes the committed deploy bundle with its precomputed vectors.
    """
    if not IN_PROCESS:
        return httpx.Client(base_url=API_URL, timeout=TIMEOUT)
    for k, v in {
        "FINSIGHT_ROOT": str(ROOT),
        "FINSIGHT_PROFILE": "lite",
        "FINSIGHT_CORPUS_FILE": "data/deploy/corpus.yaml",
        "QDRANT_PATH": "/tmp/finsight_qdrant",
        "LLM_PROVIDER": "groq",
        "RATE_LIMIT_PER_MIN": "30",
    }.items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, str(ROOT / "src"))
    from fastapi.testclient import TestClient

    from finsight.api.main import create_app

    client = TestClient(create_app())
    client.__enter__()  # runs the FastAPI lifespan: loads models + index once
    return client


# ------------------------------------------------------------------------ API calls
@st.cache_data(ttl=60, show_spinner=False)
def api_get(path: str) -> Any:
    """GET JSON from the API (cached for a minute)."""
    r = get_client().get(path)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def page_png(doc_id: str, page: int) -> bytes | None:
    """Rendered PDF page from the API (None if unavailable)."""
    try:
        r = get_client().get(f"/documents/{doc_id}/pages/{page}")
        return r.content if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


def stream_answer(payload: dict[str, Any], placeholder: Any) -> dict[str, Any]:
    """Consume the SSE stream, rendering tokens as they arrive."""
    result: dict[str, Any] = {"answer": "", "sources": [], "debug": None}
    text = ""
    event = None
    with get_client().stream("POST", "/query/stream", json=payload) as r:
        if r.status_code != 200:
            body = r.read().decode(errors="replace")
            return {"error": f"API error {r.status_code}: {body[:300]}"}
        result["request_id"] = r.headers.get("X-Request-ID", "")
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "retrieval":
                    result["sources"] = data["sources"]
                    result["debug"] = data.get("debug")
                    result["request_id"] = data.get("request_id", result.get("request_id"))
                elif event == "token":
                    text += data["text"]
                    placeholder.markdown(text + " ▌")
                elif event == "done":
                    result.update(data)
                elif event == "error":
                    result["error"] = data.get("detail", "error")
                    result["reason"] = data.get("reason") or data.get("message")
    return result


def retrieve_only(payload: dict[str, Any]) -> dict[str, Any]:
    """Fallback when the API has no LLM: show the sources only."""
    r = get_client().post("/retrieve", json=payload)
    r.raise_for_status()
    return r.json()


def send_feedback(request_id: str, rating: str) -> None:
    """POST /feedback (best effort)."""
    try:
        get_client().post("/feedback", json={"request_id": request_id, "rating": rating})
        st.toast("Thanks for the feedback!")
    except httpx.HTTPError:
        st.toast("Could not send feedback")


# --------------------------------------------------------------------- rendering
def highlight(snippet: str) -> str:
    """Snippet as a quoted, highlighted block."""
    safe = snippet.replace("<", "&lt;").replace(">", "&gt;")
    return (
        "<div style='border-left:4px solid #F58518;background:rgba(245,133,24,0.10);"
        f"padding:8px 12px;border-radius:4px;font-size:0.92rem'>{safe}</div>"
    )


def render_answer(msg: dict[str, Any], idx: int) -> None:
    """Answer text, citation chips, source panel, warnings, debug and feedback."""
    if msg.get("error"):
        st.error(msg["error"] + (f" ({msg['reason']})" if msg.get("reason") else ""))
        if msg.get("sources"):
            st.caption("Retrieved sources (retrieval-only mode):")
            for s in msg["sources"]:
                st.markdown(f"- **{s['title']}**, p.{s['page']}: {s['snippet'][:200]}…")
        return
    if msg.get("abstained"):
        st.warning("**Not found in the documents.** " + msg.get("answer", ""))
        if msg.get("sources"):
            st.caption("Closest sources:")
            for s in msg["sources"][:3]:
                st.markdown(f"- {s['title']}, p.{s['page']}")
    else:
        st.markdown(msg.get("answer", ""))
    for w in msg.get("warnings", []):
        st.warning(f"⚠ {w}")
    cits = msg.get("citations", [])
    if cits:
        labels = [f"[{c['source_id']}] {c['title'][:40]} · p.{c['page']}" for c in cits]
        choice = st.pills("Citations", labels, key=f"pills_{idx}", label_visibility="collapsed")
        if choice:
            c = cits[labels.index(choice)]
            with st.container(border=True):
                st.markdown(f"**{c['title']}** — page {c['page']}")
                st.markdown(highlight(c["snippet"]), unsafe_allow_html=True)
                png = page_png(c["doc_id"], c["page"])
                if png:
                    st.image(png, caption=f"{c['doc_id']} p.{c['page']}", width="stretch")
                else:
                    st.caption("Page image not available on this deployment.")
    meta = []
    if msg.get("latency_ms", {}).get("total"):
        meta.append(f"{msg['latency_ms']['total'] / 1000:.1f}s")
    if msg.get("model"):
        meta.append(msg["model"])
    if msg.get("prompt_version"):
        meta.append(msg["prompt_version"])
    flags = [f for f in msg.get("flags", [])]
    if flags:
        meta.append("flags: " + ", ".join(flags))
    if meta:
        st.caption(" · ".join(meta))
    if msg.get("debug"):
        render_debug(msg["debug"], msg.get("latency_ms", {}))
    rid = msg.get("request_id")
    if rid:
        c1, c2, _ = st.columns([1, 1, 10])
        if c1.button("👍", key=f"up_{idx}"):
            send_feedback(rid, "up")
        if c2.button("👎", key=f"down_{idx}"):
            send_feedback(rid, "down")


def render_debug(debug: dict[str, Any], latency: dict[str, float]) -> None:
    """Candidates per stage, latency bars and filters."""
    with st.expander("🔍 Debug: retrieval candidates, scores and latency"):
        lat = {**debug.get("latency_ms", {}), **{f"answer_{k}": v for k, v in latency.items()}}
        st.bar_chart(pd.Series({k: v for k, v in lat.items() if k != "total"}, name="ms"))
        if debug.get("suggested_filters"):
            st.caption(
                f"Suggested filters: {debug['suggested_filters']}  ·  applied: "
                f"{debug.get('filters_applied')}"
            )
        if debug.get("top_rerank_score") is not None:
            st.caption(f"Top rerank probability: {debug['top_rerank_score']:.3f}")
        for stage, cands in debug.get("stages", {}).items():
            st.markdown(f"**{stage}** ({len(cands)})")
            df = pd.DataFrame(cands)
            cols = [
                c
                for c in [
                    "rank",
                    "doc_id",
                    "page_start",
                    "chunk_type",
                    "dense_rank",
                    "bm25_rank",
                    "rrf_score",
                    "rerank_score",
                    "score",
                    "preview",
                ]
                if c in df
            ]
            st.dataframe(df[cols].head(15), hide_index=True, width="stretch")


# ------------------------------------------------------------------------ layout
def sidebar() -> dict[str, Any]:
    """Filters and settings."""
    st.sidebar.title("📑 FinSight")
    st.sidebar.caption(
        "Grounded Q&A over Indian bank annual reports, RBI/SEBI circulars and loan agreements."
    )
    try:
        ready = api_get("/ready")
        docs = api_get("/documents")
    except httpx.HTTPError as e:
        where = API_URL or "in-process engine"
        st.sidebar.error(
            f"API not reachable ({where}: {type(e).__name__}). If the app just woke up, "
            "retry in ~30s."
        )
        return {"ok": False}
    if ready.get("llm_available"):
        st.sidebar.success(f"LLM: {ready['llm_provider']} · {ready['llm_model']}")
    else:
        st.sidebar.warning("LLM unavailable — retrieval-only mode")
    titles = {d["doc_id"]: d["title"] for d in docs}
    sel = st.sidebar.multiselect("Documents", list(titles), format_func=lambda x: titles[x])
    years = sorted({d["fiscal_year"] for d in docs if d["fiscal_year"]})
    fy = st.sidebar.multiselect("Fiscal year", years)
    mode = st.sidebar.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "dense", "bm25"])
    top_k = st.sidebar.slider("Sources (top-k)", 1, 10, 5)
    auto = st.sidebar.toggle(
        "Auto-detect company/year filters",
        value=False,
        help="Rule-based; wrong filters can silently hide the answer.",
    )
    debug = st.sidebar.toggle("Debug mode", value=False)
    st.sidebar.caption(
        f"{ready.get('n_chunks', 0):,} chunks · {ready.get('embedder')} · "
        f"{ready.get('reranker')}"
    )
    filters = {}
    if sel:
        filters["doc_ids"] = sel
    if fy:
        filters["fiscal_year"] = fy
    return {
        "ok": True,
        "llm": ready.get("llm_available"),
        "filters": filters or None,
        "mode": mode,
        "top_k": top_k,
        "auto_filters": auto,
        "debug": debug,
        "docs": docs,
    }


def ask_tab(opts: dict[str, Any]) -> None:
    """Chat tab."""
    st.session_state.setdefault("messages", [])
    st.markdown(
        "Ask about the documents. Every claim is cited to a page; if the answer is not "
        "in the corpus, FinSight says so. *Not investment advice.*"
    )
    cols = st.columns(3)
    clicked = None
    for i, q in enumerate(EXAMPLES):
        if cols[i % 3].button(q, key=f"ex_{i}", width="stretch"):
            clicked = q
    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_answer(m, i)
    question = st.chat_input("e.g. What was ICICI Bank's cost-to-income ratio in fiscal 2025?")
    question = question or clicked
    if not question or not opts.get("ok"):
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    payload = {
        "question": question,
        "filters": opts["filters"],
        "mode": opts["mode"],
        "top_k": opts["top_k"],
        "auto_filters": opts["auto_filters"],
        "debug": opts["debug"],
    }
    with st.chat_message("assistant"):
        ph = st.empty()
        try:
            if opts.get("llm"):
                msg = stream_answer(payload, ph)
            else:
                res = retrieve_only(payload)
                msg = {
                    "error": "No LLM configured on the API: showing retrieved sources only.",
                    "sources": [
                        {"title": r["title"], "page": r["page_start"], "snippet": r["preview"]}
                        for r in res["results"]
                    ],
                }
        except httpx.HTTPError as e:
            msg = {"error": f"Request failed: {e}"}
        ph.empty()
        msg["role"] = "assistant"
        st.session_state.messages.append(msg)
        render_answer(msg, len(st.session_state.messages) - 1)


def eval_tab() -> None:
    """Evaluation results from reports/."""
    st.subheader("Evaluation")
    st.caption(
        "68-question gold set (dev 48 / test 20), every answer verified against its cited "
        "page. Numbers below are produced by `make eval-retrieval` / `make ablation`."
    )
    test = REPORTS / "metrics" / "test_final.json"
    if test.exists():
        st.markdown("**Final config on the held-out test split**")
        st.dataframe(pd.DataFrame(json.loads(test.read_text())), hide_index=True)
    e2e = REPORTS / "metrics" / "e2e_ablation.csv"
    if e2e.exists():
        st.markdown("**End-to-end ablation (dev): naive → final**")
        st.dataframe(pd.read_csv(e2e), hide_index=True)
    for fig, cap in [
        ("e2e_ablation.png", "End-to-end ablation"),
        ("retrieval_ablation.png", "Retrieval ablation"),
        ("abstention_threshold_curve.png", "Abstention threshold tuning"),
        ("latency_breakdown.png", "Latency per stage"),
        ("chunk_length_hist.png", "Chunk length distribution"),
    ]:
        p = REPORTS / "figures" / fig
        if p.exists():
            st.image(str(p), caption=cap)
    ret = REPORTS / "metrics" / "retrieval_ablation.csv"
    if ret.exists():
        st.markdown("**Retrieval ablation (dev)**")
        df = pd.read_csv(ret)
        st.dataframe(
            df[[c for c in df.columns if not re.match(r"ndcg@(1|3)$", c)]], hide_index=True
        )


def main() -> None:
    """Entry point."""
    opts = sidebar()
    tab1, tab2 = st.tabs(["💬 Ask", "📊 Evaluation"])
    with tab1:
        ask_tab(opts)
    with tab2:
        eval_tab()


main()
