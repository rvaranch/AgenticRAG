#!/usr/bin/env python
"""Hit the streaming /chat endpoint and print SSE events as they arrive, to
confirm tokens are actually streaming — not buffered server-side and dumped
all at once. Requires the API server to be running (uvicorn app.main:app).
"""
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE_URL = "http://127.0.0.1:8000"


def main() -> None:
    query = sys.argv[1] if len(sys.argv) > 1 else "How many days of annual leave am I entitled to?"
    payload = {"query": query, "stream": True}

    print(f"POST {BASE_URL}/chat  (stream=True)")
    print(f"Query: {query}\n")

    start = time.perf_counter()
    first_token_at: float | None = None
    token_count = 0

    with httpx.Client(timeout=60.0) as client:
        with client.stream("POST", f"{BASE_URL}/chat", json=payload) as response:
            response.raise_for_status()
            event_type = None
            for line in response.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    event_type = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data = json.loads(line.removeprefix("data:").strip())
                    if event_type == "token":
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        token_count += 1
                        print(data["text"], end="", flush=True)
                    elif event_type == "done":
                        print("\n\n--- done ---")
                        print(f"Session ID: {data['session_id']}")
                        print(f"Turn ID:    {data['turn_id']}")
                        print(f"Citations:  {data['citations']}")
                    elif event_type == "error":
                        print(f"\n[error] {data['detail']}")

    total = time.perf_counter() - start
    if first_token_at is None:
        print("\nNo tokens received.")
        return

    time_to_first_token = first_token_at - start
    print(f"\nFirst token after {time_to_first_token:.2f}s; {token_count} tokens over {total:.2f}s total.")
    if total > 0 and time_to_first_token < total * 0.9:
        print("Looks like real streaming: first token arrived well before the response finished.")
    else:
        print("First token arrived close to the end — check whether the server is buffering.")


if __name__ == "__main__":
    main()
