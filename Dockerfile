FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home app && mkdir /data && chown app /data
COPY court_agent/ court_agent/
ENV COURT_DB=/data/demo.sqlite PYTHONDONTWRITEBYTECODE=1
USER app
EXPOSE 8000
CMD ["python", "-m", "court_agent.app", "serve", "--host", "0.0.0.0"]
