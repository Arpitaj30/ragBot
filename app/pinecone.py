# import pinecone 
# from app.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_DIMENSION

# _pc = None
from pinecone import Pinecone, ServerlessSpec
from app.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_DIMENSION

_pc = None
_index = None


def get_pinecone_index():
    """Return a singleton Pinecone index (new Pinecone client API).

    Creates the index if it does not already exist.
    """
    global _pc, _index

    if _index is not None:
        return _index

    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY not set")

    _pc = Pinecone(api_key=PINECONE_API_KEY)
    existing = [i["name"] for i in _pc.list_indexes()]

    if PINECONE_INDEX_NAME not in existing:
        _pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=PINECONE_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    _index = _pc.Index(PINECONE_INDEX_NAME)
    return _index