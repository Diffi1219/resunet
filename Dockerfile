FROM continuumio/miniconda3:24.3.0-0

WORKDIR /workspace

COPY environment.yml /tmp/environment.yml

RUN conda env create -f /tmp/environment.yml && \
    conda clean -a -y

ENV PATH=/opt/conda/envs/rs_env/bin:$PATH

COPY . /workspace

CMD ["bash"]
