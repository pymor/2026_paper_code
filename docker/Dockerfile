FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        latexmk \
        texlive-fonts-recommended \
        texlive-latex-extra \
        texlive-luatex \
        texlive-pictures \
    && rm -rf /var/lib/apt/lists/*

COPY 00_setup.bash conda-linux-64.lock /opt/env/

WORKDIR /opt/env
RUN bash 00_setup.bash

ENV PATH="/opt/env/.conda_env/bin:/opt/env/.miniforge3/bin:${PATH}"

RUN /opt/env/.miniforge3/bin/conda init bash \
    && echo 'conda activate /opt/env/.conda_env' >> /root/.bashrc

# We need to overwrite the generated code-path.pth to point to the to-be-mounted code directory
RUN SITE_PACKAGES="$(/opt/env/.conda_env/bin/python -c "import site; print(site.getsitepackages()[0])")" && \
    PTH_FILE="${SITE_PACKAGES}/code-path.pth" && \
    echo "/data/code" > "$PTH_FILE"

WORKDIR /data
