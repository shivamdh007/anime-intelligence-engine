from pydantic import BaseModel


class AnimeInput(BaseModel):
    type:str
    source:str
    episodes:int
    year:int
    studios:str
    genres:str
    demographics:str
    members:int
    favorites:int


class AnimeTitleRequest(BaseModel):
    title:str