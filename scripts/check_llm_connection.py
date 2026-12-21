"""Check the configured service with a small JSON request."""

import argparse
import asyncio
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from holomotion.src.agent.io import encoded  # noqa: E402
from holomotion.src.agent.llm_client import Client, ServiceError  # noqa: E402


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log", type=Path, default=repo / ".v11-local/connectivity.jsonl"
    )
    args = parser.parse_args()
    client = Client(repo, args.log)
    try:
        print(encoded(await client.probe()), flush=True)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as err:
        print(
            str(err) if isinstance(err, ServiceError) else type(err).__name__
        )
        sys.exit(1)
