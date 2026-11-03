ARG BASE_TAG=latest
FROM sourcepole/qwc-uwsgi-base:alpine-$BASE_TAG

ARG UPDATE_DEPS=false

WORKDIR /srv/qwc_service

COPY pyproject.toml uv.lock ./

RUN \
  apk add --no-cache --update --virtual runtime-deps gdal && \
  apk add --no-cache --update --virtual build-deps g++ python3-dev gdal-dev musl-dev && \
  if [ "${UPDATE_DEPS}" = "true" ]; then \
      uv lock --upgrade; \
  fi && \
  uv sync --frozen && \
  uv cache clean && \
  apk del build-deps

COPY src /srv/qwc_service/

ENV SERVICE_MOUNTPOINT=/api/v1/oblique-imagery
