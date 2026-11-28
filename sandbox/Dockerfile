FROM python:3.11-slim-bookworm
RUN pip install --no-cache-dir pytest==9.2.0 "pygments>=2.20,<3"
WORKDIR /opt/sandbox
COPY supervisor.py checks.py worker.py ./
RUN chmod 0555 /opt/sandbox /opt/sandbox/*.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
USER 0:0
ENTRYPOINT ["python", "-I", "-B", "/opt/sandbox/supervisor.py"]
