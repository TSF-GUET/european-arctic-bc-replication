import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def load_dotenv(path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_dotenv(ROOT / ".env")

from arctic_agent.rag import EmbeddingConfig, RAGConfig, VectorStore
from arctic_agent.agent import LLMConfig

ec = EmbeddingConfig()
ll = LLMConfig()
print("embed api_key present:", bool(ec.api_key))
print("force_vision:", ec.force_vision, "| dimension:", ec.dimension)
print("base_url:", ec.base_url)
print("embed model:", ec.model)
print("deepseek key present:", bool(ll.api_key), "| chat model:", ll.model)

rag = RAGConfig()
print("qdrant path:", rag.qdrant_path)
store = VectorStore(rag, dimension=ec.dimension)
print("store points:", store.count())
