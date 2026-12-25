FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 RAGPROBE_HOME=/data

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[dashboard]"
COPY configs ./configs
COPY data ./data

RUN useradd --create-home ragprobe && mkdir /data && chown ragprobe /data
USER ragprobe
VOLUME /data

ENTRYPOINT ["ragprobe"]
CMD ["--help"]
