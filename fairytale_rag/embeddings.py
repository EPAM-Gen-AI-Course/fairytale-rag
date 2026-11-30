import os

import httpx


class EmbeddingClient:
    def __init__(self, http: httpx.Client):
        self.http = http
        self.url = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
        self.model = os.getenv("LM_STUDIO_EMBEDDING_MODEL", "aldar-embed")
        token = os.getenv("LM_STUDIO_API_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self.http.post(
                f"{self.url}/embeddings",
                headers=self.headers,
                json={"model": self.model, "input": texts},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            raise RuntimeError(f"LM Studio вернул HTTP {status}. Проверь модель {self.model}.") from error
        except httpx.RequestError as error:
            raise RuntimeError(f"Не удалось подключиться к LM Studio по адресу {self.url}.") from error

        try:
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("LM Studio вернул некорректные эмбеддинги.") from error
        if [item["index"] for item in data] != list(range(len(texts))):
            raise RuntimeError("LM Studio вернул неполный ответ с эмбеддингами.")
        if not vectors or not vectors[0] or any(
            not isinstance(vector, list) or len(vector) != len(vectors[0]) for vector in vectors
        ):
            raise RuntimeError("Эмбеддинги пусты или имеют разную размерность.")
        return vectors
