# Instance Segmentation for Picking Arm Robot

This repository provides tools and models for amodal instance segmentation, with a focus on establishing strong benchmarks for tabletop and indoor datasets such as OCID and ClearPose.

## Environment Setup

The environment has been tested on Ubuntu with Python 3.8, PyTorch 1.8.0, and Detectron2 v0.6.

1. **Python Environment**:
   ```bash
   conda create -n picking-robot python=3.8
   conda activate picking-robot
   pip install torch torchvision 
   pip install shapely torchfile opencv-python pyfastnoisesimd rapidfuzz termcolor imageio
   ```

2. **Build Custom Components**:
   From the `uoais` directory, run:
   ```bash
   python setup.py build develop 
   ```

3. **Model Weights**:
   Download the required checkpoints from [Google Drive](https://drive.google.com/drive/folders/1D5hHFDtgd5RnX__55MmpfOAM83qdGYf0) and place them in the following locations:
   - `output/R50_rgbdconcat_mlc_occatmask_hom_concat/model_final.pth`
   - `foreground_segmentation/rgbd_fg.pth`

## Running Inference on OCID Dataset

We provide specialized scripts for running and visualizing results on the OCID dataset.

### Single Sequence Inference
To run inference on a specific sequence (e.g., `top/seq01`):
```bash
cd uoais
PYTHONPATH=. .venv/bin/python tools/run_on_OCID.py \
    --dataset-path ../dataset/OCID-dataset/ARID20/table/top/seq01 \
    --use-cgnet
```

### Full Table Dataset Batch Processing
To process all sequences in the `ARID20/table` directory:
```bash
cd uoais
./scripts/run_ocid_table.sh
```

## Evaluation Benchmarks

### Evaluation on OCID Dataset
```bash
# RGB-D Fusion Model
python eval/eval_on_OCID.py --config-file configs/R50_rgbdconcat_mlc_occatmask_hom_concat.yaml

# Depth-only Model
python eval/eval_on_OCID.py --config-file configs/R50_depth_mlc_occatmask_hom_concat.yaml
```

### Evaluation on OSD Dataset
```bash
python eval/eval_on_OSD.py --config-file configs/R50_rgbdconcat_mlc_occatmask_hom_concat.yaml --use-cgnet
```

## Dataset Structure
For proper evaluation, organize the datasets as follows:
```
uoais/
└── datasets/
       ├── OCID-dataset
       │     └── ARID20
       │     └── ARID10
       └── OSD-0.20-depth
```
