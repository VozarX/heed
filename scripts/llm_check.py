"""Row 2.1: check that the LLM provider answers. Costs a fraction of a cent.

    python3 -m scripts.llm_check                      # the provider in the config (deepseek)
    python3 -m scripts.llm_check --provider ollama    # the local fallback
    python3 -m scripts.llm_check --no-extra           # without the provider's extra request fields (if it rejects them)

Prints which models the provider lists, then sends one short chat message and shows the reply, the time and the cost estimate.
The key is read from the environment or the git-ignored .env file and is never printed.
"""
import argparse

from smartarm.llm import LLMClient, LLMError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None, help="override the configured model name")
    ap.add_argument("--no-extra", action="store_true", help="send no extra request fields (e.g. the thinking switch)")
    a = ap.parse_args()
    try:
        c = LLMClient.from_config(name=a.provider)
    except LLMError as e:
        raise SystemExit(f"FAIL setup: {e}")
    p = c.provider
    if a.model:
        c.provider = p = type(p)(**{**p.__dict__, "model": a.model})
    print(f"provider {p.name}, model {p.model}, endpoint {p.base_url}")
    try:
        names = c.models()
        print(f"models offered ({len(names)}): {', '.join(names[:12])}")
        if names and p.model not in names:
            print(f"WARNING: {p.model!r} is not in that list; pass --model with one of them (or fix llm.providers.{p.name}.model in configs/default.yaml)")
    except LLMError as e:
        print(f"model list not available ({e}); trying the chat call anyway")
    msgs = [{"role": "user", "content": 'Reply with exactly this JSON and nothing else: {"ok": true}'}]
    try:
        r = c.chat(msgs, max_tokens=30, extra_body={} if a.no_extra else None)
    except LLMError as e:
        if e.status == 400 and p.extra_body and not a.no_extra:
            print(f"The provider rejected the extra request fields ({e}). Try again with --no-extra, and remove extra_body from the config.")
        elif e.status in (401, 403):
            print(f"FAIL: the key was refused ({e}). Check DEEPSEEK_API_KEY in .env.")
        elif e.status == 402:
            print(f"FAIL: the account has no balance ({e}). Top up the prepaid balance.")
        else:
            print(f"FAIL: {e}")
        raise SystemExit(1)
    print(f"reply: {r.text.strip()!r}")
    print(f"{r.prompt_tokens} + {r.completion_tokens} tokens in {r.seconds} s, about ${r.cost_usd:.6f}")
    print("OK")


if __name__ == "__main__":
    main()
