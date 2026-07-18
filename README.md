# FSDA

Core implementation of *Frequency-Guided Self-Training for Cross-Domain Coastal Wetland Mapping*.

Core classes: `FSDA`, `WaveletTransformEnhancement`, `MiTB5`, `FSDAHead`, `FairSourceOnly`, `FairDAN`, `FairDANN`, `FairAdvEnt`, `FairCLAN`, `FairAdaptSegNet`, `FairProDA`, and `FairProCA`. `FSDAHead` is the multi-scale context decoder.

## Installation

```bash
pip install -r requirements.txt \
  -f https://download.pytorch.org/whl/torch_stable.html \
  -f https://download.openmmlab.com/mmcv/dist/cu110/torch1.7.0/index.html
pip install -e .
```

## Import

```python
from fsda import FSDA, FSDAHead, MiTB5, WaveletTransformEnhancement
from fsda import FairSourceOnly, FairDAN, FairDANN, FairAdvEnt
from fsda import FairCLAN, FairAdaptSegNet, FairProDA, FairProCA
```

## License

Except for `fsda/models/mit.py`, the code is licensed under Apache-2.0. `mit.py` is distributed under the NVIDIA Source Code License for SegFormer for non-commercial research and evaluation; see `licenses/SEGFORMER_LICENSE` and `NOTICE`.
