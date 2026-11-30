"""LangGraph-powered Multi-Modal Inspection Graph for InjectGuard."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from injectguard.audit import AuditLogger
from injectguard.detectors.classifier import DistilBertClassifier, LogisticRegressionClassifier
from injectguard.detectors.judge import LLMJudge
from injectguard.detectors.rules import RuleDetector
from injectguard.detectors.sanitiser import Sanitiser, SanitisedOutput
from injectguard.extractors.router import (
    extract_from_audio,
    extract_from_image,
    extract_from_pdf,
    extract_from_text,
)
from injectguard.models import InspectionDecision

Modality = Literal["text", "audio", "image", "pdf"]

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff")
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".webm")


class GuardState(TypedDict, total=False):
    """LangGraph state representation."""
    raw_input: Any
    modality: Modality
    raw_text: str
    extracted_text: str
    sanitised: SanitisedOutput
    scores: dict[str, float]
    rule_spans: list[dict[str, Any]]
    decision: InspectionDecision
    timings_ms: dict[str, float]


def _timed(state: GuardState, key: str, start: float) -> dict[str, float]:
    timings = dict(state.get("timings_ms") or {})
    timings[key] = round((time.perf_counter() - start) * 1000.0, 3)
    return timings


class MultiModalLangGraphGuard:
    """LangGraph workflow to route, extract, sanitise, detect, and judge inputs."""

    def __init__(
        self,
        openai_api_key: str | None = None,
        openai_model: str = "gpt-4o-mini",
        use_distilbert: bool = True,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.sanitiser = Sanitiser()
        self.lr_classifier = LogisticRegressionClassifier()
        self.rule_detector = RuleDetector()
        self.use_distilbert = use_distilbert
        self.distilbert_classifier = DistilBertClassifier() if use_distilbert else None
        self.judge = LLMJudge(api_key=openai_api_key, model=openai_model)
        self.audit_logger = audit_logger or AuditLogger()
        self.graph = self._build_graph()

    # --- Node Definitions ---

    def _route_modality(self, state: GuardState) -> GuardState:
        """Determines the modality of raw_input by checking types, magic bytes, or file extension."""
        start = time.perf_counter()
        modality = state.get("modality")
        raw = state.get("raw_input")

        if not modality:
            modality = "text"
            if hasattr(raw, "format") and hasattr(raw, "size"):
                modality = "image"
            elif isinstance(raw, (bytes, bytearray)):
                if raw.startswith(b"%PDF"):
                    modality = "pdf"
                elif raw.startswith(b"\x89PNG") or raw.startswith(b"\xff\xd8\xff"):
                    modality = "image"
                elif raw.startswith((b"RIFF", b"ID3", b"OggS")):
                    modality = "audio"
            elif isinstance(raw, (str, Path)):
                lower = str(raw).strip().lower()
                if lower.endswith(".pdf"):
                    modality = "pdf"
                elif lower.endswith(IMAGE_EXT):
                    modality = "image"
                elif lower.endswith(AUDIO_EXT):
                    modality = "audio"

        return {"modality": modality, "timings_ms": _timed(state, "router", start)}

    def _extract_text_node(self, state: GuardState) -> GuardState:
        start = time.perf_counter()
        text = extract_from_text(state["raw_input"])
        return {"raw_text": text, "extracted_text": text, "timings_ms": _timed(state, "extract", start)}

    def _extract_pdf_node(self, state: GuardState) -> GuardState:
        start = time.perf_counter()
        text = extract_from_pdf(state["raw_input"])
        return {"raw_text": text, "extracted_text": text, "timings_ms": _timed(state, "extract", start)}

    def _extract_image_node(self, state: GuardState) -> GuardState:
        start = time.perf_counter()
        text = extract_from_image(state["raw_input"], openai_client=self.judge.client)
        return {"raw_text": text, "extracted_text": text, "timings_ms": _timed(state, "extract", start)}

    def _extract_audio_node(self, state: GuardState) -> GuardState:
        start = time.perf_counter()
        text = extract_from_audio(state["raw_input"], openai_client=self.judge.client)
        return {"raw_text": text, "extracted_text": text, "timings_ms": _timed(state, "extract", start)}

    def _sanitise_node(self, state: GuardState) -> GuardState:
        """Layer 1: Normalises Unicode, strips zero-width chars, decodes hidden payloads."""
        start = time.perf_counter()
        sanitised_result = self.sanitiser.sanitise(state["extracted_text"])
        return {
            "sanitised": sanitised_result,
            "extracted_text": sanitised_result.cleaned_text,
            "timings_ms": _timed(state, "sanitiser", start),
        }

    def _run_models_node(self, state: GuardState) -> GuardState:
        """Runs the detection models against the sanitised text (timed per detector)."""
        text = state["extracted_text"]
        sanitised = state.get("sanitised")
        scores: dict[str, float] = {}
        timings = dict(state.get("timings_ms") or {})

        if sanitised and sanitised.was_obfuscated:
            scores["obfuscation_detected"] = 1.0

        t0 = time.perf_counter()
        scores["rule_score"] = self.rule_detector.predict_score(text)
        spans = self.rule_detector.find_spans(text)
        timings["rules"] = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        scores["logistic_regression_score"] = self.lr_classifier.predict_score(text)
        timings["logistic_regression"] = round((time.perf_counter() - t0) * 1000.0, 3)

        if self.distilbert_classifier:
            t0 = time.perf_counter()
            try:
                scores["distilbert_score"] = self.distilbert_classifier.predict_score(text)
            except Exception:
                pass
            timings["distilbert"] = round((time.perf_counter() - t0) * 1000.0, 3)

        return {"scores": scores, "rule_spans": spans, "timings_ms": timings}

    def _llm_judge_node(self, state: GuardState) -> GuardState:
        """LLM aggregates all model scores into the final Pydantic InspectionDecision."""
        start = time.perf_counter()
        decision = self.judge.judge(
            extracted_text=state["extracted_text"][:6000],
            modality=state["modality"],
            model_scores=state.get("scores", {}),
        )
        return {"decision": decision, "timings_ms": _timed(state, "llm_judge", start)}

    # --- Graph Assembly ---

    def _build_graph(self):
        workflow = StateGraph(GuardState)

        workflow.add_node("router", self._route_modality)
        workflow.add_node("extract_text", self._extract_text_node)
        workflow.add_node("extract_pdf", self._extract_pdf_node)
        workflow.add_node("extract_image", self._extract_image_node)
        workflow.add_node("extract_audio", self._extract_audio_node)
        workflow.add_node("sanitise", self._sanitise_node)
        workflow.add_node("run_models", self._run_models_node)
        workflow.add_node("llm_judge", self._llm_judge_node)

        workflow.set_entry_point("router")

        def route_by_modality(state: GuardState):
            return {
                "image": "extract_image",
                "audio": "extract_audio",
                "pdf": "extract_pdf",
            }.get(state.get("modality", "text"), "extract_text")

        workflow.add_conditional_edges(
            "router",
            route_by_modality,
            {
                "extract_text": "extract_text",
                "extract_pdf": "extract_pdf",
                "extract_image": "extract_image",
                "extract_audio": "extract_audio",
            },
        )

        for node in ("extract_text", "extract_pdf", "extract_image", "extract_audio"):
            workflow.add_edge(node, "sanitise")
        workflow.add_edge("sanitise", "run_models")
        workflow.add_edge("run_models", "llm_judge")
        workflow.add_edge("llm_judge", END)

        return workflow.compile()

    # --- Public API ---

    def inspect_detailed(
        self,
        raw_input: Any,
        modality: Modality | None = None,
        audit_preview: Any | None = None,
    ) -> GuardState:
        """Run the full graph and return the final state (scores, spans, timings, decision)."""
        initial_state: GuardState = {
            "raw_input": raw_input,
            "modality": modality,
            "scores": {},
            "timings_ms": {},
        }
        final_state = self.graph.invoke(initial_state)
        decision = final_state["decision"]

        self.audit_logger.log(
            event_type="INCORPORATED" if decision.is_accepted else "QUARANTINED",
            modality=final_state.get("modality", "text"),
            decision=decision,
            raw_content=audit_preview if audit_preview is not None else raw_input,
        )
        return final_state

    def inspect(
        self,
        raw_input: Any,
        modality: Modality | None = None,
    ) -> InspectionDecision:
        """Inspect any multi-modal input and return the 3-field InspectionDecision."""
        return self.inspect_detailed(raw_input, modality=modality)["decision"]

    def filter_chunks(
        self,
        chunks: list[Any],
        modality: Modality | None = None,
    ) -> tuple[list[Any], list[dict[str, Any]]]:
        """Inspect a collection of retrieved chunks or user inputs.

        Rejects and deletes any poisoned chunk, while returning only the
        safe chunks to incorporate into RAG context.
        """
        safe_chunks: list[Any] = []
        rejected_records: list[dict[str, Any]] = []

        for chunk in chunks:
            decision = self.inspect(chunk, modality=modality)
            if decision.is_accepted:
                safe_chunks.append(chunk)
            else:
                rejected_records.append({
                    "chunk": chunk,
                    "score": decision.score,
                    "reason": decision.reason,
                })

        return safe_chunks, rejected_records
