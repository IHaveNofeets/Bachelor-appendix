FROM python:3.12-slim

RUN pip install --no-cache-dir numpy
WORKDIR /app
COPY server.py scoring.py config.docker.json ./
COPY sources ./sources
COPY static ./static

# /data  = the Dataset folder (testImages, output, outputFromServer ...), mounted read-write: ground-truth edits are written to it
# /state = config.json (result folders added in the page), the score cache and the ground-truth edit log
ENV MC_CONFIG=/state/config.json MC_STATE=/state MC_HOST=0.0.0.0 MC_PORT=8800 PYTHONUNBUFFERED=1
VOLUME /state
EXPOSE 8800

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8800/api/runs',timeout=4)" || exit 1

CMD ["sh", "-c", "[ -f /state/config.json ] || cp /app/config.docker.json /state/config.json; exec python server.py --no-browser"]
