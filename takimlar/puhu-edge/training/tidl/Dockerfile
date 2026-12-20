FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl python3-pip libgvc6 && rm -rf /var/lib/apt/lists/*
ENV SOC=am67a TIDL_TOOLS_PATH=/opt/tidl_tools LD_LIBRARY_PATH=/opt/tidl_tools \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /opt
# Kartın C7x yazılımı ağ sürümü 0x20250429 bekler. 11_00_08 çıktıları bu kartta yüklenmez.
ARG REL=11_00_06_00
COPY requirements.txt .
RUN set -eux; \
    base=https://software-dl.ti.com/jacinto7/esd/tidl-tools/${REL}; \
    wheel=onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl; \
    curl -fsSL --retry 3 "$base/TIDL_TOOLS/AM67A/tidl_tools.tar.gz" -o tools.gz; \
    curl -fsSL --retry 3 "$base/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/$wheel" -o "$wheel"; \
    curl -fsSL --retry 3 "https://github.com/TexasInstruments/edgeai-tidl-tools/archive/refs/tags/$REL.tar.gz" -o tag.gz; \
    echo "24506b955d2059ebf6890d3b8be507dc0f3e427d2f54a99ead6eab762386e318  tools.gz" | sha256sum -c -; \
    echo "d96e1f8823cecf58444924103d98697d8d7df96007b604eb613f437e2d3b64ab  $wheel" | sha256sum -c -; \
    echo "63268ed74077703ae218a6276a34af298ccb7a6876b7fca7a3afb79eae1bb03c  tag.gz" | sha256sum -c -; \
    tar xzf tools.gz; \
    rm tidl_tools/libvx_tidl_rt.so.1.0; \
    ln -s libvx_tidl_rt.so tidl_tools/libvx_tidl_rt.so.1.0; \
    tar xzf tag.gz --strip-components=1 "edgeai-tidl-tools-$REL/osrt-model-tools"; \
    python3 -m pip install --only-binary=:all: -r requirements.txt "./$wheel"; \
    python3 -m pip install --no-deps ./osrt-model-tools; \
    python3 -c 'from osrt_model_tools.onnx_tools import tidl_onnx_model_optimizer; import onnxruntime as rt; print(rt.get_available_providers())'; \
    rm -rf tools.gz tag.gz "$wheel" osrt-model-tools
COPY *.py /opt/bin/
ENV PATH=/opt/bin:$PATH
WORKDIR /work
