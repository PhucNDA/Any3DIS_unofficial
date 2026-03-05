# Installation Guide

1\) Environment requirements

We use Python 3.10 for Any3DIS

Install core packages:
```
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118

```

Install torch_scatter: the version must match your ``python`` version. It is recommended to visit [torch_scatter](https://data.pyg.org/whl/torch-1.12.1+cu113.html) and download the corresponding version.
In our case, we use:
```
pip install torch_scatter-2.1.2+pt23cu118-cp310-cp310-linux_x86_64
```

2\) Install Any3DIS:

```
pip install -r requirements.txt
pip install torchmetrics
```

3\) Install [segment-anything-2](https://ai.meta.com/sam2/), we modified the models to work with ours Any3DIS, so install the repo locally is needed: 
```
cd segmenter2d/segment-anything-2
pip install -e .
```

4\) Install CUDA ops FPS: 
```
cd util3d/
# Setup PointNet operator
cd ./pointnet2
python3 setup.py bdist_wheel
cd ./dist
pip3 install <.whl>
```


# Download pretrained foundation models

Download and save the pretrained foundation models:
```
foundation_model:
  sam2_checkpoint: './data/checkpoints/sam2_hiera_large.pt'
  clip_checkpoint: './data/checkpoints/ViT-L-14-336px.pt'
```