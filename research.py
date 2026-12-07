import argparse
import logging
import os
import re
import sys
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException
from docx import Document
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from trafilatura import extract, fetch_url
from trafilatura.settings import use_config

from relevance import evaluate_rankers
from relevance import rank_sources as score_sources
from relevance import save_label
from report_formatting import render_report

load_dotenv()

logger = logging.getLogger(__name__)

FETCH_CONFIG = use_config()
FETCH_CONFIG.set("DEFAULT", "DOWNLOAD_TIMEOUT", "12")
FETCH_CONFIG.set("DEFAULT", "MAX_FILE_SIZE", str(5 * 1024 * 1024))


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_API_KEY")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )
    model = os.getenv("HF_MODEL")
    if not token:
        raise RuntimeError("Set HUGGINGFACE_API_KEY or HF_TOKEN in your .env file.")
    if not model:
        raise RuntimeError("Set HF_MODEL to an Inference Providers model ID.")
    return ChatOpenAI(
        model=model,
        base_url="https://router.huggingface.co/v1",
        api_key=token,
        temperature=0,
        max_tokens=4096,
    )


class Plan(BaseModel):
    queries: list[str] = Field(description="3 distinct web search queries")


plan_parser = PydanticOutputParser(pydantic_object=Plan)


class State(TypedDict):
    topic: str
    queries: list[str]
    sources: list[dict]
    report: str
    outputs: list[str]
    skip_review: bool


def plan(state: State) -> dict:
    result = get_llm().invoke(
        f"Write 3 distinct web search queries to research: {state['topic']}\n"
        f"{plan_parser.get_format_instructions()}"
    )
    return {"queries": plan_parser.parse(result.text).queries}


class WebSearchError(RuntimeError):
    """The web search did not return usable sources."""


def search(state: State) -> dict:
    sources = []
    with DDGS(timeout=10) as ddgs:
        for query in state["queries"]:
            try:
                sources.extend(ddgs.text(query, max_results=4))
            except DDGSException as error:
                logger.warning("A web search query failed: %s", error)
        if not sources:
            for backend in ("auto", "startpage"):
                try:
                    sources = ddgs.text(state["topic"], max_results=4, backend=backend)
                except DDGSException as error:
                    logger.warning("Web search fallback (%s) failed: %s", backend, error)
                    continue
                if sources:
                    break
    if not sources:
        raise WebSearchError("Web search returned no sources for this topic.")
    return {"sources": sources}


def rank_sources(state: State) -> dict:
    unique_sources = []
    seen_urls = set()
    for source in state["sources"]:
        url = source.get("href", "")
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        unique_sources.append(source)

    if not unique_sources:
        raise WebSearchError("Web search returned no sources for this topic.")

    return {"sources": score_sources(state["topic"], unique_sources)[:8]}


def review_sources(state: State) -> dict:
    if state.get("skip_review", False):
        return {}
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Source review needs an interactive terminal; use --no-review to skip it."
        )

    approved = []
    for index, source in enumerate(state["sources"], 1):
        print(f"\n[{index}] {source.get('title', 'Untitled')}")
        print(
            f"Relevance: {source.get('relevance', 0.0):.3f} ({source.get('ranker', 'tfidf-baseline')})"
        )
        print(source.get("body", ""))
        print(source.get("href", ""))
        while True:
            answer = input("Relevant and include it? [y/N/q] ").strip().casefold()
            if answer in {"y", "yes", "n", "no", "", "q", "quit"}:
                break
            print("Enter y, n, or q.")
        if answer in {"q", "quit"}:
            break
        relevant = answer in {"y", "yes"}
        save_label(state["topic"], source, relevant)
        if relevant:
            approved.append(source)

    if not approved:
        raise RuntimeError(
            "No sources were approved. Labels were saved for the sources you reviewed."
        )
    return {"sources": approved}


def fetch_pages(state: State) -> dict:
    enriched = []
    for source in state["sources"][:5]:
        item = dict(source)
        url = str(item.get("href", ""))
        parsed_url = urlsplit(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            item["evidence"] = item.get("body", "")
            item["evidence_type"] = "search snippet"
            enriched.append(item)
            continue

        downloaded = fetch_url(url, config=FETCH_CONFIG)
        page_text = (
            extract(
                downloaded,
                url=url,
                config=FETCH_CONFIG,
                include_comments=False,
                favor_precision=True,
            )
            if downloaded
            else None
        )
        if page_text and len(page_text.strip()) >= 250:
            item["evidence"] = page_text.strip()[:12000]
            item["evidence_type"] = "full page"
        else:
            item["evidence"] = item.get("body", "")
            item["evidence_type"] = "search snippet"
        enriched.append(item)
    return {"sources": enriched}


def write(state: State) -> dict:
    context = "\n\n".join(
        f"[{i}] {s['title']} ({s['href']})\n"
        f"Evidence type: {s.get('evidence_type', 'search snippet')}\n"
        f"{s.get('evidence', s.get('body', ''))}"
        for i, s in enumerate(state["sources"], 1)
    )
    response = get_llm().invoke(
        f"Write a clear, detailed research report about '{state['topic']}' using "
        "only claims supported by the approved evidence below. Aim for 1,000 to "
        "1,400 words; write less only when the evidence cannot support a longer "
        "report. Organize it with an executive summary, key findings, detailed "
        "analysis, limitations or uncertainties, and a conclusion. Explain "
        "important context and differences between sources, and avoid repeating "
        "the same point. Cite factual claims with the matching numeric citation, "
        "such as [1]. Never invent a citation or claim. If evidence is insufficient, "
        "say so clearly. Do not add a source list; it will be generated from the "
        f"source records.\n\n{context}"
    )
    source_count = len(state["sources"])
    report = re.sub(
        r"\[(\d+)\]",
        lambda match: (
            match.group(0)
            if 1 <= int(match.group(1)) <= source_count
            else "[citation unavailable]"
        ),
        response.text.strip(),
    )
    return {"report": report}


def export_reports(state: State) -> dict:
    output_dir = Path(os.getenv("REPORT_DIR", "reports"))
    if not output_dir.is_absolute():
        output_dir = Path(__file__).parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = (
        re.sub(r"[^a-z0-9]+", "-", state["topic"].lower()).strip("-")[:80].rstrip("-")
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    basename = f"{slug or 'research'}-{timestamp}-{uuid.uuid4().hex[:8]}"
    word_path = output_dir / f"{basename}.docx"
    pdf_path = output_dir / f"{basename}.pdf"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    document = Document()
    render_report(
        document, state["report"], state["sources"],
        f"Research Report: {state['topic']}", generated_at, pdf_path,
    )
    document.save(word_path)
    return {"outputs": [str(word_path), str(pdf_path)]}


graph = (
    StateGraph(State)
    .add_node("plan", plan)
    .add_node("search", search)
    .add_node("rank_sources", rank_sources)
    .add_node("review_sources", review_sources)
    .add_node("fetch_pages", fetch_pages)
    .add_node("write", write)
    .add_node("export_reports", export_reports)
    .add_edge(START, "plan")
    .add_edge("plan", "search")
    .add_edge("search", "rank_sources")
    .add_edge("rank_sources", "review_sources")
    .add_edge("review_sources", "fetch_pages")
    .add_edge("fetch_pages", "write")
    .add_edge("write", "export_reports")
    .add_edge("export_reports", END)
    .compile()
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compare TF-IDF and logistic regression using saved labels.",
    )
    parser.add_argument(
        "--no-review", action="store_true", help="Skip interactive source approval."
    )
    parser.add_argument("topic", nargs="*", help="Research topic")
    args = parser.parse_args()

    if args.evaluate:
        try:
            print(evaluate_rankers())
        except ValueError as error:
            parser.error(str(error))
        raise SystemExit(0)

    topic = " ".join(args.topic) or "state of small language models in 2026"
    result = graph.invoke({"topic": topic, "skip_review": args.no_review})
    print(result["report"])
    print("\nSaved reports:")
    for output in result["outputs"]:
        print(f"- {output}")
