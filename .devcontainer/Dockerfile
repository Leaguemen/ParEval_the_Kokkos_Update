FROM ubuntu:24.04

RUN apt-get update && \
    apt-get install -y \
        wget \
        build-essential \
        libgmp-dev libmpfr-dev libmpc-dev \
        cmake \
        git \
        curl \
        pkg-config \
        libssl-dev \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /builddir
WORKDIR /builddir
RUN wget https://ftp.tsukuba.wide.ad.jp/software/gcc/releases/gcc-12.4.0/gcc-12.4.0.tar.gz && \
    tar -xzf gcc-12.4.0.tar.gz && \
    cd gcc-12.4.0 && \
    ./configure --prefix=/usr/local/gcc-12.4.0 \
    --enable-language=c,c++ --disable-multilib && \
    make -j4 && \
    make install && \
    rm -rf gcc-12.4.0

RUN wget https://download.open-mpi.org/release/open-mpi/v5.0/openmpi-5.0.8.tar.gz && \
    tar -xzf openmpi-5.0.8.tar.gz && \
    cd openmpi-5.0.8 && \
    ./configure --prefix=/usr/local/openmpi-5.0.8 && \
    make -j4 && \
    make install && \
    rm -rf openmpi-5.0.8


RUN git clone https://github.com/openai/codex.git && \
    cd codex/codex-rs && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && \
    . "$HOME/.cargo/env" && \
    rustup component add rustfmt && \
    rustup component add clippy && \
    cargo build

RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash && \
    . "$HOME/.nvm/nvm.sh" && \
    nvm install 22 && \
    node -v && \
    nvm current && \
    npm -v

RUN git clone https://github.com/google-gemini/gemini-cli && \
    . "$HOME/.nvm/nvm.sh" && \
    cd gemini-cli && \
    npm install

RUN apt-get update && \
    apt-get install -y \
    ripgrep \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/usr/local/gcc-12.4.0/bin:/usr/local/openmpi-5.0.8/bin:/home/ubuntu/.cargo/bin:${PATH}"

WORKDIR /workspace
USER ubuntu
