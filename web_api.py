import os
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import research
from diagrams import generate_diagram, safe_download_name

app = FastAPI(title="Research Assistant API")
runs: dict[str, dict[str, Any]] = {}


class TopicRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)


class ReviewRequest(BaseModel):
    decisions: dict[str, bool]


class DiagramRequest(BaseModel):
    description: str = Field(min_length=10, max_length=4000)
    diagram_type: Literal["flowchart", "architecture"]


def _report_dir() -> Path:
    path = Path(os.getenv("REPORT_DIR", "reports"))
    return path if path.is_absolute() else Path(research.__file__).parent / path


def _public_source(source: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "id": str(index),
        "title": source.get("title", "Untitled"),
        "url": source.get("href", ""),
        "snippet": source.get("body", ""),
        "relevance": source.get("relevance", 0.0),
        "ranker": source.get("ranker", "tfidf-baseline"),
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/diagrams")
def create_diagram(request: DiagramRequest) -> dict[str, Any]:
    try:
        diagram = generate_diagram(
            request.description.strip(), request.diagram_type, research.get_llm()
        )
    except RuntimeError as error:
        raise HTTPException(
            status_code=503, detail=f"Diagram generation unavailable: {error}"
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"Diagram generation failed: {error}"
        ) from error
    diagram["download_name"] = safe_download_name(diagram["title"])
    return diagram


@app.post("/api/research")
def start_research(request: TopicRequest) -> dict[str, Any]:
    topic = request.topic.strip()
    if len(topic) < 3:
        raise HTTPException(
            status_code=422, detail="Topic must contain at least 3 characters."
        )

    try:
        queries = research.plan({"topic": topic})["queries"]
        sources = research.search({"topic": topic, "queries": queries})["sources"]
        sources = research.rank_sources({"topic": topic, "sources": sources})["sources"]
    except research.WebSearchError as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "web_search_unavailable",
                "message": "Web search couldn't find sources. Try again or rephrase your question.",
            },
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=503, detail=f"Research service unavailable: {error}"
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"Research preparation failed: {error}"
        ) from error

    run_id = uuid.uuid4().hex
    runs[run_id] = {"topic": topic, "queries": queries, "sources": sources}
    return {
        "run_id": run_id,
        "topic": topic,
        "queries": queries,
        "sources": [
            _public_source(source, index) for index, source in enumerate(sources)
        ],
    }


@app.post("/api/research/{run_id}/review")
def review_sources(run_id: str, request: ReviewRequest) -> dict[str, Any]:
    run = runs.get(run_id)
    if run is None:
        raise HTTPException(
            status_code=404, detail="Research run not found or expired."
        )

    sources = run["sources"]
    expected_ids = {str(index) for index in range(len(sources))}
    if set(request.decisions) != expected_ids:
        raise HTTPException(
            status_code=422,
            detail="Submit an approve/reject decision for every source.",
        )

    approved = []
    try:
        for index, source in enumerate(sources):
            decision = request.decisions[str(index)]
            research.save_label(run["topic"], source, decision)
            if decision:
                approved.append(source)
        if not approved:
            raise HTTPException(
                status_code=422, detail="Approve at least one source to write a report."
            )

        enriched = research.fetch_pages({"sources": approved})["sources"]
        report = research.write({"topic": run["topic"], "sources": enriched})["report"]
        outputs = research.export_reports(
            {"topic": run["topic"], "sources": enriched, "report": report}
        )["outputs"]
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"Report generation failed: {error}"
        ) from error

    return {
        "topic": run["topic"],
        "report": report,
        "sources": [
            {
                **_public_source(source, index),
                "evidence_type": source.get("evidence_type", "search snippet"),
            }
            for index, source in enumerate(enriched)
        ],
        "downloads": [
            {
                "format": Path(output).suffix.lstrip("."),
                "url": f"/api/reports/{Path(output).name}",
            }
            for output in outputs
        ],
    }


@app.get("/api/reports/{filename}")
def download_report(filename: str) -> FileResponse:
    report_dir = _report_dir().resolve()
    candidate = (report_dir / filename).resolve()
    if candidate.parent != report_dir or candidate.suffix not in {".docx", ".pdf"}:
        raise HTTPException(status_code=404, detail="Report not found.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(candidate, filename=candidate.name)
