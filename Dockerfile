FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY build_native.py .
COPY vectorcore vectorcore
RUN python build_native.py

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=build /app/build /app/build
COPY neurostack neurostack
COPY web web
RUN useradd -m -u 10001 app && mkdir /app/data && chown -R app:app /app/data
USER app
ENV NEUROSTACK_DATA=/app/data
EXPOSE 8000
CMD ["uvicorn","neurostack.api:app","--host","0.0.0.0","--port","8000","--workers","1"]
