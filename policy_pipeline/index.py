"""Give every chunk of the approved policies an embedding, so it can be found by meaning.

Only chunks without an embedding from the configured model are sent to OpenAI. Each batch is
saved before the next one is sent, so after a failure the next run carries on from there.

Run from the project root:  python -m policy_pipeline.index
"""
import math
import sys

from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, OpenAIError, RateLimitError
from sqlalchemy import or_, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from policy_pipeline.config import EMBEDDING_DIMENSIONS, settings
from policy_pipeline.db import get_session
from policy_pipeline.models import Chunk, PolicyVersion
from policy_pipeline.save import current_org

FIRST_BATCH = 5  # checked in the database before the rest is sent
BATCH_SIZE = 100


class IndexingError(Exception):
    """What was saved is not right."""


def openai_client() -> OpenAI:
    """Waits and tries again by itself when OpenAI is busy or the rate limit is reached."""
    key = settings.openai_api_key.get_secret_value().strip()
    if not key:
        sys.exit("OPENAI_API_KEY is empty in .env")
    return OpenAI(api_key=key, max_retries=8, timeout=60)


def explain(error: OpenAIError) -> str:
    """The reason in our own words, because the message from OpenAI can show part of the key."""
    if isinstance(error, AuthenticationError):
        return "OpenAI did not accept the key in .env"
    if isinstance(error, RateLimitError):
        if error.code == "insufficient_quota":
            return "The OpenAI account has no credit left"
        return "The OpenAI rate limit is still reached after several tries. Run this again later"
    if isinstance(error, APIConnectionError):
        return "OpenAI could not be reached. Check the internet connection"
    status = f", status {error.status_code}" if isinstance(error, APIStatusError) else ""
    return f"OpenAI returned an error ({type(error).__name__}{status})"


def embed(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:
    """One vector for each text, in the same order, and the tokens used."""
    response = client.embeddings.create(
        model=settings.embedding_model, input=texts, dimensions=EMBEDDING_DIMENSIONS)
    vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
    if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIMENSIONS for v in vectors):
        raise IndexingError("OpenAI did not return one full vector for each text")
    return vectors, response.usage.total_tokens


def waiting_chunks(session: Session, org_id) -> list[tuple]:
    """The id and text of each chunk to embed."""
    rows = session.execute(
        select(Chunk.id, Chunk.heading_path, Chunk.content)
        .join(PolicyVersion, PolicyVersion.id == Chunk.version_id)
        .where(Chunk.org_id == org_id, PolicyVersion.status == "approved",
               or_(Chunk.embedding.is_(None), Chunk.embedding_model != settings.embedding_model))
        .order_by(PolicyVersion.file_path, Chunk.position))
    return [(row.id, f"{row.heading_path}\n{row.content}") for row in rows]


def save_vectors(session: Session, ids: list, vectors: list[list[float]]) -> None:
    session.execute(update(Chunk), [
        {"id": id, "embedding": vector, "embedding_model": settings.embedding_model}
        for id, vector in zip(ids, vectors)])


def check_saved(session: Session, org_id, ids: list, vectors: list[list[float]]) -> None:
    """Read the chunks back: right model, same numbers, and each is found first by its own vector."""
    for id, vector in zip(ids, vectors):
        saved, model, digest = session.execute(
            select(Chunk.embedding, Chunk.embedding_model, Chunk.content_hash).where(Chunk.id == id)).one()
        if model != settings.embedding_model or len(saved) != EMBEDDING_DIMENSIONS:
            raise IndexingError("A chunk was saved with the wrong model or vector size")
        if not all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(saved, vector)):
            raise IndexingError("A saved vector is not the one that was received")
        nearest = session.scalar(
            select(Chunk.content_hash).where(Chunk.org_id == org_id, Chunk.embedding_model == model)
            .order_by(Chunk.embedding.cosine_distance(vector)).limit(1))
        if nearest != digest:
            raise IndexingError("A chunk is not found first by its own vector")


def index_chunks(client: OpenAI, org_id, open_session=get_session) -> tuple[int, int]:
    """Embed what is waiting. Returns the number of chunks and the tokens used."""
    with open_session() as session:
        waiting = waiting_chunks(session, org_id)
    batches = [waiting[:FIRST_BATCH]] + [
        waiting[i:i + BATCH_SIZE] for i in range(FIRST_BATCH, len(waiting), BATCH_SIZE)]
    done = tokens = 0
    for number, batch in enumerate(batches if waiting else []):
        ids = [id for id, _ in batch]
        vectors, used = embed(client, [text for _, text in batch])
        with open_session() as session:  # each batch is its own transaction
            save_vectors(session, ids, vectors)
            if number == 0:  # a failed check undoes this batch and stops
                check_saved(session, org_id, ids, vectors)
        done, tokens = done + len(batch), tokens + used
        print(f"  {done} of {len(waiting)} chunks saved" + (", the first ones are checked" if number == 0 else ""))
    return done, tokens


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        with get_session() as session:
            org_id = current_org(session)
        done, tokens = index_chunks(openai_client(), org_id)
    except OpenAIError as error:
        sys.exit(f"{explain(error)}. What was saved so far is kept")
    except IndexingError as error:
        sys.exit(f"{error}. Stopped")
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    print(f"{done} chunks embedded with {settings.embedding_model}, {tokens} tokens used" if done
          else "Every chunk already has its embedding")


if __name__ == "__main__":
    main()
