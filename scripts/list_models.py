import argparse
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

def main() -> int:
    ap = argparse.ArgumentParser(description="List models available to an OpenAI organization for your API key.")
    ap.add_argument("--org", default=os.environ.get("OPENAI_ORGANIZATION"), help="OpenAI organization ID")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="OpenAI API key (or set OPENAI_API_KEY)")
    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit("Missing API key. Provide --api-key or set OPENAI_API_KEY.")

    client = OpenAI(api_key=args.api_key, organization=args.org)

    models = client.models.list()
    ids = sorted([m.id for m in models.data])

    for mid in ids:
        print(mid)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())