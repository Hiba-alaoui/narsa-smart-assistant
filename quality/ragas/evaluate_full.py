"""Evaluate the recorded NARSA RAG runs using the validated RAGAS pilot setup."""

import argparse
import asyncio
import csv
import hashlib
import io
import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "qa-out" / "ragas"
INPUT_FILE = DIRECTORY / "narsa_ragas_full_collected.jsonl"
OUTPUT_FILE = DIRECTORY / "ragas_full_scores.json"
CSV_FILE = DIRECTORY / "ragas_full_scores.csv"
SUMMARY_FILE = DIRECTORY / "ragas_full_summary.csv"

JUDGE_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-2"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
METRICS = ("faithfulness", "response_relevancy", "context_precision", "context_recall")
LANGUAGES = ("fr", "ar", "darija", "arabizi")


def atomic_write(path, content, encoding="utf-8"):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding=encoding, newline="")
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise SystemExit(
                    f"Fichier verrouille: {path}. Fermez-le. Copie: {temporary}"
                )
            time.sleep(2)


def csv_text(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def load_dataset(path):
    raw = path.read_bytes()
    rows = [
        json.loads(line)
        for line in raw.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(rows) != 60 or len({r["id"] for r in rows}) != 60:
        raise SystemExit("Dataset inattendu: 60 cas uniques requis.")
    documentary = [r for r in rows if r["case_type"] == "documentary"]
    behavioral = [r for r in rows if r["case_type"] == "behavioral"]
    if len(documentary) != 54 or len(behavioral) != 6:
        raise SystemExit(
            "Dataset inattendu: 54 documentaires et 6 comportementaux requis."
        )
    eligible = [r for r in documentary if r["collection_status"] == "collected"]
    for row in eligible:
        contexts = row.get("retrieved_contexts")
        if not (
            row.get("context_trace_valid") is True
            and row.get("agent_used") is True
            and row.get("generated") is True
            and row.get("cached") is False
            and isinstance(contexts, list)
            and contexts
            and all(isinstance(c, str) and c.strip() for c in contexts)
            and isinstance(row.get("reference"), str)
            and row["reference"].strip()
            and isinstance(row.get("response"), str)
            and row["response"].strip()
            and isinstance(row.get("user_input"), str)
            and row["user_input"].strip()
        ):
            raise SystemExit(f"Cas marque collected mais incomplet: {row['id']}")
    if not eligible:
        raise SystemExit("Aucun cas documentaire exploitable.")
    return rows, documentary, eligible, hashlib.sha256(raw).hexdigest()


def new_report(config, eligible):
    return {
        "configuration": config,
        "results": {
            r["id"]: {
                "language": r["language"],
                "generation_model": r.get("generation_model"),
                "contexts_count": len(r["retrieved_contexts"]),
                "scores": {},
            }
            for r in eligible
        },
        "incidents": [],
    }


def summarize(rows, documentary, eligible, report):
    def group(name, doc, ready):
        ids = {r["id"] for r in ready}
        results = [report["results"][i]["scores"] for i in ids]
        n = len(doc)
        result = {
            "group": name,
            "documentary_cases": n,
            "eligible_cases": len(ids),
            "fully_scored_cases": sum(all(m in s for m in METRICS) for s in results),
            "eligibility_rate": len(ids) / n if n else None,
            "collection_statuses": dict(Counter(r["collection_status"] for r in doc)),
            "metrics": {},
        }
        for metric in METRICS:
            values = [s[metric] for s in results if metric in s]
            result["metrics"][metric] = {
                "mean": sum(values) / len(values) if values else None,
                "scored_cases": len(values),
                "eligible_cases": len(ids),
            }
        return result

    return {
        "total_cases": len(rows),
        "behavioral_cases": sum(r["case_type"] == "behavioral" for r in rows),
        "overall": group("all", documentary, eligible),
        "by_language": {
            lang: group(
                lang,
                [r for r in documentary if r["language"] == lang],
                [r for r in eligible if r["language"] == lang],
            )
            for lang in LANGUAGES
        },
        "excluded_documentary_cases": [
            {
                "id": r["id"],
                "language": r["language"],
                "collection_status": r["collection_status"],
                "response_status": r.get("response_status"),
            }
            for r in documentary
            if r["collection_status"] != "collected"
        ],
        "note": (
            "RAGAS means are conditional on eligible and scored documentary cases. "
            "Empty contexts, missing agent traces and behavioral cases are not assigned "
            "artificial RAGAS scores. Eligibility is reported separately."
        ),
    }


def checkpoint(report, rows, documentary, eligible):
    report["summary"] = summarize(rows, documentary, eligible, report)
    atomic_write(
        OUTPUT_FILE,
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )


def export_csv(report, rows):
    fields = [
        "id",
        "case_type",
        "language",
        "collection_status",
        "response_status",
        "generation_model",
        "context_trace_valid",
        "contexts_count",
        "evaluation_status",
        *METRICS,
    ]
    cases = []
    for row in rows:
        scores = report["results"].get(row["id"], {}).get("scores", {})
        if row["case_type"] == "behavioral":
            status = "behavioral_not_scored"
        elif row["collection_status"] != "collected":
            status = "documentary_not_eligible"
        elif len(scores) == len(METRICS):
            status = "scored"
        else:
            status = "pending_or_partial"
        cases.append(
            {
                "id": row["id"],
                "case_type": row["case_type"],
                "language": row["language"],
                "collection_status": row["collection_status"],
                "response_status": row.get("response_status"),
                "generation_model": row.get("generation_model"),
                "context_trace_valid": row.get("context_trace_valid"),
                "contexts_count": len(row.get("retrieved_contexts") or []),
                "evaluation_status": status,
                **{m: scores.get(m) for m in METRICS},
            }
        )
    atomic_write(CSV_FILE, csv_text(fields, cases), encoding="utf-8-sig")

    summary = report["summary"]
    groups = [summary["overall"], *summary["by_language"].values()]
    fields = [
        "group",
        "documentary_cases",
        "eligible_cases",
        "fully_scored_cases",
        "eligibility_rate",
        "metric",
        "mean",
        "scored_cases",
    ]
    entries = []
    for group in groups:
        for name, metric in group["metrics"].items():
            entries.append(
                {
                    **{k: group[k] for k in fields[:5]},
                    "metric": name,
                    "mean": metric["mean"],
                    "scored_cases": metric["scored_cases"],
                }
            )
    atomic_write(SUMMARY_FILE, csv_text(fields, entries), encoding="utf-8-sig")


def error_kind(error):
    # Instructor may wrap the HTTP status in a nested error or its message.
    chunks = []
    current = error
    seen = set()
    for _ in range(8):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        chunks.extend(
            [
                type(current).__name__,
                str(current),
                str(getattr(current, "status_code", "")),
            ]
        )
        current = current.__cause__ or current.__context__
    message = " ".join(chunks).lower()
    if re.search(r"\b(401|403)\b", message) or "api key not valid" in message:
        return "authentication"
    if ("per day" in message or "perday" in message or "daily" in message) and (
        "quota" in message or "limit" in message or "429" in message
    ):
        return "daily_quota"
    if (
        re.search(r"\b429\b", message)
        or "resource_exhausted" in message
        or "rate limit" in message
    ):
        return "quota"
    if re.search(r"\b(500|502|503|504)\b", message) or any(
        s in message
        for s in (
            "internalservererror",
            "serviceunavailable",
            "timeout",
            "connectionerror",
            "temporarily unavailable",
        )
    ):
        return "transient"
    return "other"


def metric_arguments(row):
    question = row["user_input"]
    response = row["response"]
    contexts = row["retrieved_contexts"]
    reference = row["reference"]
    return {
        "faithfulness": dict(
            user_input=question, response=response, retrieved_contexts=contexts
        ),
        "response_relevancy": dict(user_input=question, response=response),
        "context_precision": dict(
            user_input=question, reference=reference, retrieved_contexts=contexts
        ),
        "context_recall": dict(
            user_input=question, reference=reference, retrieved_contexts=contexts
        ),
    }


def print_summary(report):
    summary = report["summary"]
    overall = summary["overall"]
    n = overall["eligible_cases"]
    print("\n" + "=" * 60)
    print("BILAN RAGAS - NARSA SMART ASSISTANT")
    print("=" * 60)
    print("Cas enregistres :", summary["total_cases"], "/ 60")
    print("Cas documentaires :", overall["documentary_cases"])
    print("Cas eligibles :", n, "/", overall["documentary_cases"])
    print("Cas entierement evalues :", overall["fully_scored_cases"], "/", n)
    print("Taux exploitabilite :", f"{100 * overall['eligibility_rate']:.2f}%")
    print("Cas comportementaux (evaluation separee) :", summary["behavioral_cases"])
    print("\nSCORES GLOBAUX (cas eligibles et evalues)")
    for name, item in overall["metrics"].items():
        value = "N/A" if item["mean"] is None else f"{item['mean']:.4f}"
        print(f"{name}: {value} ({item['scored_cases']}/{n})")
    print("\nSCORES PAR LANGUE")
    for lang, group in summary["by_language"].items():
        print(
            f"\n{lang}: {group['fully_scored_cases']}/{group['eligible_cases']} evalues; "
            f"{group['eligible_cases']}/{group['documentary_cases']} eligibles"
        )
        for name, item in group["metrics"].items():
            value = "N/A" if item["mean"] is None else f"{item['mean']:.4f}"
            print(
                f"  {name}: {value} ({item['scored_cases']}/{group['eligible_cases']})"
            )
    print("\nJSON :", OUTPUT_FILE)
    print("CSV par cas :", CSV_FILE)
    print("CSV synthese :", SUMMARY_FILE)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs="+", default=None)
    parser.add_argument("--pause", type=float, default=10)
    parser.add_argument("--retry-wait", type=float, default=75)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.pause < 0 or args.retry_wait <= 0:
        parser.error("Delais invalides.")

    import ragas
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    rows, documentary, eligible, dataset_hash = load_dataset(INPUT_FILE)
    config = {
        "ragas_version": ragas.__version__,
        "judge_model": JUDGE_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "dataset_sha256": dataset_hash,
        "metrics": list(METRICS),
    }
    if OUTPUT_FILE.exists():
        report = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
        if report["configuration"] != config:
            raise SystemExit(
                "Dataset ou configuration modifies. Ne pas melanger les scores."
            )
        if set(report["results"]) != {r["id"] for r in eligible}:
            raise SystemExit("Rapport incompatible avec les cas eligibles.")
        for result in report["results"].values():
            if any(
                m not in METRICS
                or not isinstance(s, (int, float))
                or not math.isfinite(s)
                for m, s in result["scores"].items()
            ):
                raise SystemExit("Score sauvegarde invalide.")
    else:
        report = new_report(config, eligible)
    selected = [r for r in eligible if args.case is None or r["id"] in args.case]
    if args.case and set(args.case) != {r["id"] for r in selected}:
        raise SystemExit("Identifiant inconnu ou non eligible.")
    checkpoint(report, rows, documentary, eligible)
    if args.summary_only or all(
        len(report["results"][r["id"]]["scores"]) == len(METRICS) for r in selected
    ):
        export_csv(report, rows)
        print_summary(report)
        return

    key = getpass("Cle API Gemini : ").strip()
    if not key:
        raise SystemExit("Cle Gemini manquante.")
    print("Cle recue :", len(key), "caracteres")
    print("Version RAGAS :", ragas.__version__)
    print("Modele juge :", JUDGE_MODEL)
    print("Embeddings :", EMBEDDING_MODEL)
    print("Cas eligibles :", len(eligible), "/", len(documentary))
    print("Cas selectionnes :", len(selected))
    try:
        async with AsyncOpenAI(
            api_key=key, base_url=BASE_URL, max_retries=0, timeout=120.0
        ) as client:
            llm = llm_factory(
                JUDGE_MODEL,
                provider="openai",
                client=client,
                adapter="instructor",
                temperature=0,
                max_tokens=8192,
            )
            embeddings = embedding_factory(
                "openai", model=EMBEDDING_MODEL, client=client
            )
            metrics = {
                "faithfulness": Faithfulness(llm=llm),
                "response_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
                "context_precision": ContextPrecision(llm=llm),
                "context_recall": ContextRecall(llm=llm),
            }
            for index, row in enumerate(selected, 1):
                case_id = row["id"]
                scores = report["results"][case_id]["scores"]
                print(
                    f"\n--- Cas {index}/{len(selected)} : {case_id} ({row['language']}) ---"
                )
                print("Question :", row["user_input"])
                arguments = metric_arguments(row)
                for name, metric in metrics.items():
                    if name in scores:
                        print(f"{name}: {scores[name]:.4f} (conserve)")
                        continue
                    for attempt in range(1, 4):
                        try:
                            result = await metric.ascore(**arguments[name])
                            score = float(result.value)
                            if not math.isfinite(score):
                                raise ValueError("Score non fini.")
                        except Exception as error:
                            kind = error_kind(error)
                            report["incidents"].append(
                                {
                                    "id": case_id,
                                    "metric": name,
                                    "attempt": attempt,
                                    "type": kind,
                                    "exception": type(error).__name__,
                                    "time_utc": datetime.now(timezone.utc).isoformat(),
                                }
                            )
                            checkpoint(report, rows, documentary, eligible)
                            print(
                                f"Incident {kind}: {case_id}/{name}, tentative {attempt}/3."
                            )
                            print(str(error).replace(key, "[CLE MASQUEE]")[:500])
                            if kind not in {"quota", "transient"} or attempt == 3:
                                raise SystemExit(
                                    "Evaluation suspendue. Les scores deja calcules sont conserves. "
                                    "Relancez la meme commande apres resolution de l'incident."
                                ) from None
                            wait = args.retry_wait * attempt
                            print(f"Attente automatique : {wait:g} s")
                            await asyncio.sleep(wait)
                        else:
                            scores[name] = score
                            checkpoint(report, rows, documentary, eligible)
                            print(f"{name}: {score:.4f}")
                            await asyncio.sleep(args.pause)
                            break
    finally:
        checkpoint(report, rows, documentary, eligible)
        export_csv(report, rows)
        print_summary(report)


if __name__ == "__main__":
    asyncio.run(main())
