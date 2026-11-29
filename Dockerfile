FROM continuumio/miniconda3:24.3.0-0

WORKDIR /workspace

COPY environment.yml /tmp/environment.yml

RUN conda env create -f /tmp/environment.yml && \
    conda run -n resune python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126 && \
    conda clean -a -y

ENV PATH=/opt/conda/envs/resune/bin:$PATH

COPY . /workspace

CMD ["bash"]
