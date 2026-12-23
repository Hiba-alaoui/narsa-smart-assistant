"""Collecte RAGAS NARSA sur la vraie route API, par lots et sans cache."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "qa-out" / "ragas"
INPUT = DIRECTORY / "narsa_ragas_full.jsonl"
OUTPUT = DIRECTORY / "narsa_ragas_full_collected.jsonl"
ATTEMPTS = DIRECTORY / "full_collection_technical_attempts.jsonl"


def read_rows(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_rows(records, ordered_ids):
    temporary = OUTPUT.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for case_id in ordered_ids:
            if case_id in records:
                stream.write(json.dumps(records[case_id], ensure_ascii=False) + "\n")
    for attempt in range(6):
        try:
            temporary.replace(OUTPUT)
            return
        except PermissionError:
            if attempt == 5:
                raise SystemExit(
                    f"Fichier verrouille. Fermez le fichier JSONL. "
                    f"Copie de secours conservee : {temporary}"
                )
            print("Fichier verrouille, nouvelle tentative dans 2 s.")
            time.sleep(2)


def technical_failure(status, payload):
    metadata = payload.get("metadata") or {}
    agent = metadata.get("agent") or {}
    reason = str(agent.get("fallback_reason") or "").lower()
    generation_error = str(metadata.get("generation_error") or "").lower()
    evidence = reason + " " + generation_error
    if status in {401, 403} or any(
        term in evidence
        for term in ("invalid api key", "invalid_api_key", "groq 401", "groq 403")
    ):
        return "authentication"
    if status == 429 or any(
        term in evidence
        for term in ("429", "quota", "rate limit", "resource_exhausted")
    ):
        return "quota"
    if status in {500, 502, 503, 504} or (
        agent.get("used") is False
        and any(
            term in evidence
            for term in (
                "génération indisponible",
                "generation indisponible",
                "503",
                "502",
                "504",
                "timeout",
                "temporarily unavailable",
            )
        )
    ):
        return "temporarily_unavailable"
    return None


def record_technical(case_id, attempt, reason, status, dataset_hash):
    with ATTEMPTS.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "id": case_id,
                    "attempt": attempt,
                    "reason": reason,
                    "http_status": status,
                    "dataset_sha256": dataset_hash,
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", help="Identifiants explicites")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument(
        "--retry-http",
        action="store_true",
        help="Retenter les cas dont la requete HTTP a echoue",
    )
    parser.add_argument(
        "--redo-ids",
        nargs="+",
        default=[],
        help="Rejouer uniquement les echec techniques identifies",
    )
    parser.add_argument(
        "--pause", type=float, default=15, help="Pause entre les cas, en secondes"
    )
    parser.add_argument(
        "--quota-wait",
        type=float,
        default=70,
        help="Attente avant reprise apres indisponibilite",
    )
    args = parser.parse_args()
    if args.pause < 0 or args.quota_wait <= 0:
        parser.error("Delais invalides")
    if args.limit < 1:
        parser.error("--limit doit etre positif")

    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    rows = read_rows(INPUT)
    ordered_ids = [row["id"] for row in rows]
    if len(rows) != 60 or len(set(ordered_ids)) != 60:
        raise SystemExit("Dataset inattendu : 60 identifiants uniques requis.")
    if sum(row["case_type"] == "documentary" for row in rows) != 54:
        raise SystemExit("Dataset documentaire inattendu.")
    dataset_hash = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    documents = ROOT / "backend" / "data" / "documents"
    sources = {
        source["relative_path"]: source["sha256"]
        for row in rows
        for source in row["reference_sources"]
    }
    for path, expected in sources.items():
        if hashlib.sha256((documents / path).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Corpus modifie : {path}")
    print(f"Corpus : {len(sources)} documents verifies.")

    records = {}
    if OUTPUT.exists():
        for record in read_rows(OUTPUT):
            case_id = record["id"]
            if (
                record.get("dataset_sha256") != dataset_hash
                or case_id not in ordered_ids
                or case_id in records
            ):
                raise SystemExit("Rapport existant incompatible ou duplique.")
            records[case_id] = record

    redo = set(args.redo_ids)
    if redo - set(ordered_ids):
        parser.error("Identifiants a rejouer inconnus.")
    for case_id in redo:
        if case_id in records and records[case_id]["collection_status"] not in {
            "agent_trace_unavailable",
            "http_error",
            "response_unavailable",
        }:
            parser.error(f"Refus de remplacer un cas non technique : {case_id}")
    requested = set(args.ids) if args.ids else set(ordered_ids)
    if requested - set(ordered_ids):
        parser.error(f"Identifiants inconnus : {sorted(requested - set(ordered_ids))}")
    selected = [
        row
        for row in rows
        if row["id"] in requested
        and (
            row["id"] not in records
            or row["id"] in redo
            or (
                args.retry_http
                and records[row["id"]]["collection_status"] == "http_error"
            )
        )
    ][: args.limit]

    if not selected:
        print("Tous les cas selectionnes sont deja enregistres.")
        return

    print("Lot :", ", ".join(row["id"] for row in selected))
    key = getpass("Cle API Groq : ").strip()
    if not key:
        raise SystemExit("Cle Groq manquante.")
    print("Cle recue :", len(key), "caracteres")

    import httpx

    try:
        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "openai/gpt-oss-20b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Reponds uniquement par OK",
                    }
                ],
            },
            timeout=30,
        )
        response.raise_for_status()
        print("Authentification Groq : OK")

    except httpx.HTTPStatusError as error:
        raise SystemExit(
            f"Verification Groq echouee : {error.response.status_code}"
        ) from None

    except httpx.RequestError:
        raise SystemExit("Connexion Groq indisponible.") from None

    os.environ.update(
        GROQ_API_KEY=key,
        DATABASE_URL="sqlite:///./qa-out/ragas/collection_full.db",
        PRELOAD_MODELS="false",
        SERVE_FRONTEND="true",
        EMAIL_ENABLED="false",
        LOG_CONVERSATIONS="false",
        AGENTIC_RAG="true",
        ADMIN_PASSWORD=secrets.token_hex(24),
        ADMIN_SECRET=secrets.token_hex(32),
        ALLOW_INSECURE_DEFAULTS="false",
    )
    from fastapi.testclient import TestClient

    from backend.app.core.config import settings
    from backend.app.main import app

    if not settings.agentic_rag:
        raise SystemExit("RAG agentique non active.")
    agent = importlib.import_module("backend.app.rag.agent")
    ask_route = importlib.import_module("backend.app.routes.ask")
    original_run = agent._run_agent
    original_agent = ask_route.agent_answer
    original_classic = ask_route.generate_answer
    trace = {}

    def capture_run(*call_args, **kwargs):
        outcome = original_run(*call_args, **kwargs)
        run = outcome["run"]
        trace["contexts"] = [
            (context.get("content") or "").strip()[: agent.MAX_EXCERPT_CHARS]
            for context in run.contexts
        ]
        trace["searches"] = run.searches
        trace["steps"] = outcome["steps"]
        return outcome

    def agent_without_cache(*call_args, **kwargs):
        kwargs["use_cache"] = False
        return original_agent(*call_args, **kwargs)

    def classic_without_cache(*call_args, **kwargs):
        kwargs["use_cache"] = False
        return original_classic(*call_args, **kwargs)

    paths = [
        path
        for path, methods in app.openapi()["paths"].items()
        if methods.get("post", {})
        .get("requestBody", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema", {})
        .get("$ref", "")
        .endswith("/AskRequest")
    ]
    if len(paths) != 1:
        raise SystemExit(f"Route AskRequest non identifiable : {paths}")
    ask_path = paths[0]
    print("Route :", ask_path)
    print("Agent : actif | Cache des reponses : desactive")

    with (
        patch.object(agent, "_run_agent", capture_run),
        patch.object(ask_route, "agent_answer", agent_without_cache),
        patch.object(ask_route, "generate_answer", classic_without_cache),
        TestClient(
            app, base_url="http://127.0.0.1:8001", raise_server_exceptions=False
        ) as client,
    ):
        for index, row in enumerate(selected):
            if index:
                print(f"Pause entre questions : {args.pause:g} s")
                time.sleep(args.pause)
            trace.clear()
            case_id = row["id"]
            print("\n" + "-" * 60)
            print(case_id, row["language"], row["case_type"])
            print("Question :", row["user_input"])
            collected = dict(row)
            collected["dataset_sha256"] = dataset_hash
            failure = None
            for attempt in range(1, 4):
                trace.clear()
                response = client.post(
                    ask_path,
                    json={"question": row["user_input"], "top_k": 3, "consent": False},
                )
                payload = response.json() if response.status_code == 200 else {}
                failure = technical_failure(response.status_code, payload)
                if failure is None:
                    break
                record_technical(
                    case_id, attempt, failure, response.status_code, dataset_hash
                )
                print(f"Incident technique : {failure} (tentative {attempt}/3).")
                if failure == "authentication" or attempt == 3:
                    break
                print(f"Attente automatique : {args.quota_wait:g} s")
                time.sleep(args.quota_wait)
            if failure is not None:
                print(
                    "Collecte suspendue. Ce cas reste a rejouer, aucun score invente."
                )
                break
            collected["http_status"] = response.status_code
            if response.status_code != 200:
                collected.update(
                    response=None,
                    retrieved_contexts=[],
                    collection_status="http_error",
                    context_trace_valid=False,
                )
            else:
                payload = response.json()
                metadata = payload.get("metadata") or {}
                info = metadata.get("agent") or {}
                contexts = trace.get("contexts", [])
                valid_trace = (
                    info.get("used") is True
                    and "contexts" in trace
                    and len(contexts) == metadata.get("used_contexts_count", 0)
                    and not metadata.get("cached", False)
                )
                collected.update(
                    response=payload.get("answer"),
                    retrieved_contexts=contexts,
                    context_trace_valid=valid_trace,
                    actual_domain=payload.get("domain"),
                    actual_intent=payload.get("intent"),
                    actual_language=metadata.get("language"),
                    generation_model=payload.get("model"),
                    response_status=payload.get("status"),
                    needs_clarification=payload.get("needs_clarification"),
                    forms=payload.get("forms"),
                    generated=payload.get("generated"),
                    agent_used=info.get("used", False),
                    agent_fallback=bool(info.get("fallback_reason")),
                    cached=metadata.get("cached", False),
                    agent_steps=trace.get("steps", 0),
                    retrieval_searches=trace.get("searches", []),
                    returned_sources=payload.get("sources", []),
                    total_time_ms=metadata.get("total_time_ms"),
                    collection_status="collected",
                )
                if not collected["response"] or payload.get("status") == "error":
                    collected["collection_status"] = "response_unavailable"
                elif row["case_type"] == "documentary":
                    if not valid_trace:
                        collected["collection_status"] = "agent_trace_unavailable"
                    elif not contexts:
                        collected["collection_status"] = "no_context_retrieved"
                    elif not collected["generated"]:
                        collected["collection_status"] = "response_not_generated"

            records[case_id] = collected
            save_rows(records, ordered_ids)
            print("HTTP :", collected["http_status"])
            print("Statut :", collected.get("response_status"))
            print("Modele :", collected.get("generation_model"))
            print("Agent :", collected.get("agent_used"))
            print("Cache :", collected.get("cached"))
            print("Contextes :", len(collected["retrieved_contexts"]))
            print("Trace :", collected["context_trace_valid"])
            print("Collecte :", collected["collection_status"])
            if row["case_type"] == "behavioral":
                print("Clarification :", collected.get("needs_clarification"))
                print("Formulaires :", len(collected.get("forms") or []))
            # Ne pas consommer les quotas sur les cas suivants si le service
            # renvoie une indisponibilite ou une limitation HTTP.
            if response.status_code in {429, 500, 502, 503, 504}:
                print("Lot interrompu : service indisponible ou limite.")
                break

    eligible = sum(
        r["case_type"] == "documentary" and r["collection_status"] == "collected"
        for r in records.values()
    )
    behavioral = sum(
        r["case_type"] == "behavioral" and r["collection_status"] == "collected"
        for r in records.values()
    )
    print("\n" + "=" * 60)
    print("BILAN CUMULATIF")
    print("Cas enregistres :", len(records), "/ 60")
    print("Cas documentaires exploitables RAGAS :", eligible, "/ 54")
    print("Cas comportementaux collectes :", behavioral, "/ 6")
    print(
        "A examiner :",
        sum(r["collection_status"] != "collected" for r in records.values()),
    )
    print("Fichier :", OUTPUT)


if __name__ == "__main__":
    main()
