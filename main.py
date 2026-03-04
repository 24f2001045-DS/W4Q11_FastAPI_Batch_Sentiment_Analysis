from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from textblob import TextBlob

app = FastAPI()

# Allow external access (important for graders)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SentimentRequest(BaseModel):
    sentences: List[str]


def get_sentiment(sentence: str):
    polarity = TextBlob(sentence).sentiment.polarity

    if polarity > 0.1:
        return "happy"
    elif polarity < -0.1:
        return "sad"
    else:
        return "neutral"


# Root endpoint (needed for Render health check)
@app.get("/")
def root():
    return {"message": "Sentiment API running"}


@app.post("/sentiment")
def sentiment_analysis(request: SentimentRequest):

    results = []

    for sentence in request.sentences:
        sentiment = get_sentiment(sentence)

        results.append({
            "sentence": sentence,
            "sentiment": sentiment
        })

    return {"results": results}