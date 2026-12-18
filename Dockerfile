# qsim -- multi-stage build. No external quantum SDK is installed.
# Offline use: build once online, then `docker save` (see LAB_QUICKSTART.md).
ARG BASE=python:3.12-slim-bookworm

FROM ${BASE} AS builder
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy>=1.24,<3" "pybind11>=2.11" "psutil>=5.9"
WORKDIR /src
COPY . .
# PORTABLE: the C++ core dispatches SIMD at run time; no -march=native is used.
RUN python build_cpp.py --force \
 && python -c "from core_engine import cpp_backend as c, kernels as k; assert c.available(), c.info(); print(c.info()['status'], k.info())"

FROM ${BASE} AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy>=1.24,<3" "psutil>=5.9"
WORKDIR /opt/qsim
COPY --from=builder /src /opt/qsim
# Eigen headers are only needed to compile. `validate` writes result JSON inside the tree.
RUN rm -rf third_party webapp api \
 && find . -name '*.so' -exec touch {} + \
 && chmod -R a+rwX validation reports \
 && printf '#!/bin/sh\nPYTHONPATH=/opt/qsim exec python -m public_api.quantum_core "$@"\n' > /usr/local/bin/qsim \
 && chmod 755 /usr/local/bin/qsim
ENV PYTHONPATH=/opt/qsim PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 1000 --create-home qsim && mkdir -p /work && chown qsim /work
USER qsim
WORKDIR /work
ENTRYPOINT ["qsim"]
CMD ["--help"]
