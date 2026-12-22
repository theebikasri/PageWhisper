"""
PageWhisper utility script to verify Gemini API connectivity and check
availability of the configured embedding and generation models.
"""

from utils.config import EMBEDDING_MODEL, GENERATION_MODEL, PageWhisperError, load_api_key
from utils.embeddings import EmbeddingModel
from utils.llm import GeminiLLM


def main() -> None:
    api_key = load_api_key()
    if not api_key:
        print("ERROR: GEMINI_API_KEY was not found in .env or environment variables.")
        return

    llm = GeminiLLM(api_key=api_key, model_name=GENERATION_MODEL)
    embedder = EmbeddingModel(api_key=api_key, model_name=EMBEDDING_MODEL)

    print(f"Checking generation model ({GENERATION_MODEL})...")
    ok_gen, info_gen = llm.check_availability()
    print(f"  Status: {'OK' if ok_gen else 'FAILED'} — {info_gen}")

    print(f"Checking embedding model ({EMBEDDING_MODEL})...")
    ok_emb, info_emb = embedder.check_availability()
    print(f"  Status: {'OK' if ok_emb else 'FAILED'} — {info_emb}")

    print("\nAvailable Gemini models:")
    try:
        for name in llm.list_available_models():
            if "gemini" in name.lower() or "embedding" in name.lower():
                print(f"  - {name}")
    except PageWhisperError as err:
        print(f"  Could not list models: {err.user_message}")


if __name__ == "__main__":
    main()
