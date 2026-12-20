# TIDL derleme ortamı (yalnız PC, x86). TI'nin setup.sh'ının yalnız ONNX derleme için gereken kısmı;
# torch/timm/gluoncv kurulmaz. Sürüm REL ile seçilir (edgeai-tidl-tools tag'i); kart eşlemesi README.md'de.
#   docker build --build-arg REL=11_00_06_00 -t gagahertz-tidl:11_00_06_00 training/tidl
# Üç sürümü birden derlemek için: training/tidl/yedek_derle.sh
FROM ubuntu:22.04
ARG REL=11_00_06_00
ARG SOC=AM67A
ARG URL=https://software-dl.ti.com/jacinto7/esd/tidl-tools
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip wget ca-certificates \
        libyaml-cpp0.7 libgomp1 graphviz && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 pyyaml \
        $URL/$REL/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
RUN mkdir -p /opt && cd /opt && wget --quiet $URL/$REL/TIDL_TOOLS/$SOC/tidl_tools.tar.gz \
        && tar -xzf tidl_tools.tar.gz && rm tidl_tools.tar.gz \
        && cd tidl_tools && ([ -e libvx_tidl_rt.so.1.0 ] || ln -s libvx_tidl_rt.so libvx_tidl_rt.so.1.0)
ENV TIDL_TOOLS_PATH=/opt/tidl_tools \
    LD_LIBRARY_PATH=/opt/tidl_tools:/opt/tidl_tools/osrt_deps \
    SOC=am67a
WORKDIR /is
