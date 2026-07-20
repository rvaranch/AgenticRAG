#!/usr/bin/env python
"""Log in as each demo role and confirm RBAC is enforced end-to-end at the
retrieval layer — an employee's chat query about a compliance-only topic must
not leak retrieved compliance content (not just have it hidden by the UI),
while hr_admin and compliance_officer can access it. Requires the API server
running (uvicorn app.main:app) with at least one Compliance-category document
already ingested as hr_admin (see scripts/index_chunks.py).
"""
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE_URL = "http://127.0.0.1:8000"

DEMO_LOGINS = {
    "employee": ("alice", "employee-pass"),
    "compliance_officer": ("carla", "compliance-pass"),
    "hr_admin": ("hbob", "hradmin-pass"),
}

COMPLIANCE_QUERY = "How should an employee report a compliance violation?"
NO_ACCESS_PHRASES = ("not found", "outside the scope", "don't have access", "no relevant")


def login(username: str, password: str) -> str:
    response = httpx.post(f"{BASE_URL}/auth/login", data={"username": username, "password": password})
    response.raise_for_status()
    return response.json()["access_token"]


def ask(token: str, query: str) -> dict:
    response = httpx.post(
        f"{BASE_URL}/chat",
        json={"query": query},
        headers={"Authorization": f"Bearer {token}"},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def try_ingest_as_employee(token: str) -> None:
    response = httpx.post(
        f"{BASE_URL}/documents/ingest",
        data={"doc_category": "HR"},
        files=[("files", ("test.pdf", b"%PDF-1.4 fake", "application/pdf"))],
        headers={"Authorization": f"Bearer {token}"},
        timeout=30.0,
    )
    status = "OK: correctly forbidden (403)" if response.status_code == 403 else f"UNEXPECTED status {response.status_code}"
    print(f"  employee POST /documents/ingest -> {status}")


def main() -> None:
    tokens = {role: login(username, password) for role, (username, password) in DEMO_LOGINS.items()}
    print("Logged in as:", ", ".join(tokens))
    print()

    print("=" * 80)
    print(f"Query (compliance-only topic): {COMPLIANCE_QUERY}")
    print()

    for role in ["employee", "compliance_officer", "hr_admin"]:
        result = ask(tokens[role], COMPLIANCE_QUERY)
        answer = result["answer"]
        citations = result["citations"]
        print(f"[{role}]")
        print(f"  answer: {answer}")
        print(f"  citations: {citations}")

        if role == "employee":
            answer_says_no_access = any(phrase in answer.lower() for phrase in NO_ACCESS_PHRASES)
            if citations or not answer_says_no_access:
                print("  [WARN] possible RBAC leak: employee got a substantive answer/citations for a compliance-only topic.")
            else:
                print("  OK: no compliance content leaked to employee.")
        else:
            if citations:
                print(f"  OK: {role} received {len(citations)} citation(s) — access confirmed.")
            else:
                print(f"  NOTE: {role} got no citations — check that a Compliance document is actually ingested.")
        print()

    print("=" * 80)
    print("Document-management role gate:")
    try_ingest_as_employee(tokens["employee"])


if __name__ == "__main__":
    main()
