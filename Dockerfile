FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY models ./models
COPY data ./data

EXPOSE 10000

CMD ["uvicorn","app.api:app","--host","0.0.0.0","--port","10000"]