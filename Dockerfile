FROM python:3.15-slim@sha256:614f36057c9e5cc2d5e0f537d9e6986170e27bc010d05aefe969ab3e11da9f5f
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONSAFEPATH=1 \
    PYTHONPATH=/opt/community/src OPENBLAS_NUM_THREADS=1 HOME=/tmp
COPY scripts/community-requirements.txt /tmp/community.txt
RUN pip install --disable-pip-version-check --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/community.txt && pip check
COPY LICENSE /opt/community/
COPY src/s1 /opt/community/src/s1/
COPY src/s1ops /opt/community/src/s1ops/
COPY scripts/container_demo.py /opt/community/
COPY --chmod=755 scripts/s1 /usr/local/bin/s1
RUN ln -s /usr/local/bin/s1 /usr/local/bin/s1ops
WORKDIR /data
USER 10001:10001
EXPOSE 8765
CMD ["python", "/opt/community/container_demo.py"]
