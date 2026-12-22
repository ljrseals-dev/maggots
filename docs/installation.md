# Installation

Use Python 3.10 or newer and install a PyTorch wheel compatible with the host. Install Maggots with `python -m pip install -e .`. CUDA support depends on the installed PyTorch build and compatible NVIDIA drivers. Maggots does not download CUDA, models, or checkpoints. TOML parsing uses the Python 3.11 standard library; JSON configuration works on supported Python versions. Optional RAM inventory uses psutil when installed.
