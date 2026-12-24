"""One small non-document request to verify the Python gateway client."""

from nir_project.baseline.gateway import MODELS, Gateway, json_answer


def main() -> None:
    reply = Gateway()(MODELS[0], 'Return only JSON: {"status":"ok"}', 512)
    if json_answer(reply) != {"status": "ok"}:
        raise SystemExit("Unexpected smoke response")
    print("Gateway OK")
    for key in (
        "response_model",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "elapsed_seconds",
    ):
        print(f"{key}: {reply.get(key)}")


if __name__ == "__main__":
    main()
