from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import RamaConfig
from .pipeline import RamaParaphraserSystem

app = FastAPI(title="Rama Paraphraser V1", version="1.0.0")


class ParaphraseRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    verbose: bool = False


@lru_cache(maxsize=1)
def get_system():
    return RamaParaphraserSystem(RamaConfig.from_env())


@app.get("/health")
def health():
    return {"status": "ok", "service": "rama-paraphraser", "version": "1.0.0"}


@app.post("/paraphrase")
def paraphrase(request: ParaphraseRequest):
    try:
        result = get_system().process(request.text, verbose=request.verbose)
        return result.to_dict()
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
