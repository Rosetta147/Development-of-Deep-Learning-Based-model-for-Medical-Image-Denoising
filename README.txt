CT Denoising with Dual-Branch NAFNet-CNCL

This project implements a modular CT image denoising pipeline for paired low-dose / full-dose DICOM data.

The model predicts two outputs from a noisy CT slice:

- a denoised clean image
- a noise map

The codebase is organized so that data loading, model definition, training, evaluation, prediction, visualization, and utilities are separated into different modules. This is a refactor of the earlier single-script workflow where dataset handling, model code, training loop, checkpointing, and visualization were mixed together.

--------------------------------------------------------------------------------
OVERVIEW
--------------------------------------------------------------------------------

The pipeline is designed for paired CT denoising experiments where:

- QD = noisy / quarter-dose image
- FD = clean / full-dose image

Each paired sample is:

1. loaded from DICOM
2. converted to Hounsfield Units (HU)
3. clipped to a selected HU range
4. normalized using the noisy-image statistics
5. converted into:
   - noisy input
   - clean target
   - noise target

The model uses a dual-branch NAFNet-style design:

- one branch predicts clean content directly
- one branch predicts noise
- the final clean estimate is fused from both branches

--------------------------------------------------------------------------------
PROJECT STRUCTURE
--------------------------------------------------------------------------------

project/
│
├── train.py
├── evaluate.py
├── predict.py
├── config.py
│
├── data/
│   ├── __init__.py
│   ├── schemas.py
│   ├── datasets.py
│   └── collate.py
│
├── models/
│   ├── __init__.py
│   ├── base.py
│   ├── nafnet_cncl.py
│   └── factory.py
│
├── training/
│   ├── __init__.py
│   ├── losses.py
│   ├── trainer.py
│   ├── checkpointing.py
│   └── metrics.py
│
├── visualization/
│   ├── __init__.py
│   └── dicom_plotter.py
│
└── utils/
    ├── __init__.py
    ├── seed.py
    └── device.py

--------------------------------------------------------------------------------
MAIN FILES
--------------------------------------------------------------------------------

config.py
Stores experiment settings in dataclasses:
- dataset paths and preprocessing options
- model architecture parameters
- loss weights
- training hyperparameters
- experiment save directory

data/schemas.py
Defines the shared data structures used across the project:
- normalization stats
- sample metadata
- dataset sample objects
- model output objects

data/datasets.py
Loads paired DICOM samples from CSV and prepares:
- noisy input
- clean target
- noise target
- metadata

data/collate.py
Builds batched objects from dataset samples so the DataLoader works cleanly with custom dataclasses.

models/base.py
Defines the common denoiser interface.

models/nafnet_cncl.py
Contains:
- NAFNet-style blocks
- U-shaped branch definition
- dual-branch clean/noise generator

models/factory.py
Builds the selected model from the config so train.py does not depend on one hardcoded architecture.

training/losses.py
Computes:
- clean reconstruction loss
- noise reconstruction loss
- total weighted loss

training/trainer.py
Handles:
- one training epoch
- one validation epoch
- forward pass
- loss computation
- backward pass
- optimization step
- metric averaging

training/checkpointing.py
Saves:
- latest checkpoint
- best checkpoint
- per-epoch checkpoint
- training history
- config metadata

training/metrics.py
Provides extra evaluation metrics such as:
- MAE
- MSE
- PSNR
- SSIM

visualization/dicom_plotter.py
Displays model inputs, targets, and predictions using DICOM-derived window settings.

train.py
Main training entry point.

evaluate.py
Runs evaluation on a validation or test split and reports losses and image-quality metrics.

predict.py
Runs inference and saves outputs such as:
- predicted clean image
- predicted noise map
- optional target arrays
- preview figures
- metadata

--------------------------------------------------------------------------------
DATA FORMAT
--------------------------------------------------------------------------------

The dataset is described by CSV files such as:

- train_split.csv
- val_split.csv
- test_split.csv

Required CSV columns
qd_path,fd_path

Optional CSV columns
patient_id,thickness,instance_number

Example
qd_path,fd_path,patient_id,thickness,instance_number
/path/to/qd_001.dcm,/path/to/fd_001.dcm,P001,1.0,35
/path/to/qd_002.dcm,/path/to/fd_002.dcm,P001,1.0,36

--------------------------------------------------------------------------------
PREPROCESSING
--------------------------------------------------------------------------------

For each paired sample:

1. the QD and FD DICOM slices are loaded
2. raw pixels are converted to HU using:
   - RescaleSlope
   - RescaleIntercept
3. both images are clipped to the configured HU range
4. both images are normalized using the QD image mean and std
5. the noise target is computed as:

noise = noisy_normalized - clean_normalized

This keeps the noisy input and clean target in the same normalized scale.

--------------------------------------------------------------------------------
MODEL OUTPUT
--------------------------------------------------------------------------------

The model returns a named output object with:

- clean: predicted clean image
- noise: predicted noise map

This is cleaner than packing both outputs into unnamed tensor channels and makes the training loop easier to maintain. In the original script, the trainer had to manually slice channel 0 as clean and channel 1 as noise.

--------------------------------------------------------------------------------
CONFIGURATION
--------------------------------------------------------------------------------

All major settings are defined in config.py.

Typical configuration groups:

- DataConfig
- ModelConfig
- LossConfig
- TrainConfig
- ExperimentConfig

Examples of settings include:

- train/val/test CSV paths
- HU clipping range
- model width and block counts
- learning rate and optimizer betas
- batch size
- number of epochs
- checkpoint directory

--------------------------------------------------------------------------------
TRAINING
--------------------------------------------------------------------------------

Run training with:

python train.py

Training will:

- load the training split
- build the configured model
- compute clean/noise losses
- save checkpoints
- save training history

Saved outputs
Inside the experiment folder, checkpoints are saved such as:

checkpoint_last.pth
checkpoint_best.pth
checkpoint_epoch_001.pth
history.json

--------------------------------------------------------------------------------
EVALUATION
--------------------------------------------------------------------------------

Run evaluation with:

python evaluate.py

Evaluation will:

- load a saved checkpoint
- run the model on the selected split
- compute:
  - total loss
  - clean loss
  - noise loss
  - clean MAE
  - clean PSNR
  - clean SSIM
- optionally visualize predictions

In evaluate.py, you can change:

- which split to use (val or test)
- which checkpoint to load
- how many visualizations to show

--------------------------------------------------------------------------------
PREDICTION
--------------------------------------------------------------------------------

Run prediction with:

python predict.py

Prediction will:

- load a saved checkpoint
- run inference on the selected split
- save outputs for each sample

Typical saved files per sample:

noisy_hu.npy
pred_clean_hu.npy
pred_noise_hu.npy
target_clean_hu.npy
target_noise_hu.npy
meta.json
preview.png

--------------------------------------------------------------------------------
VISUALIZATION
--------------------------------------------------------------------------------

The plotting utilities convert normalized outputs back to HU-like scale for display.

Displayed views can include:

- noisy input
- target clean
- target noise
- predicted clean
- predicted noise

Window center and width are read from DICOM headers when available, with fallback defaults when missing.

--------------------------------------------------------------------------------
METRICS
--------------------------------------------------------------------------------

Implemented metrics include:

- MAE: mean absolute error
- MSE: mean squared error
- PSNR: peak signal-to-noise ratio
- SSIM: structural similarity index

At the moment, PSNR and SSIM are computed on normalized tensors with a fixed data range for consistent experiment comparison.

--------------------------------------------------------------------------------
REPRODUCIBILITY
--------------------------------------------------------------------------------

The project includes utilities for deterministic behavior:

- Python seed
- NumPy seed
- PyTorch seed
- CUDA seed
- deterministic DataLoader generator
- worker seeding

These are handled in utils/seed.py.

--------------------------------------------------------------------------------
EXTENDING THE PROJECT
--------------------------------------------------------------------------------

Add a new model
1. create a new file in models/
2. make it follow the BaseDenoiser interface
3. register it in models/factory.py
4. change config.model.name

Add a new metric
1. implement it in training/metrics.py
2. import it in evaluate.py
3. include it in the evaluation report

Add a new dataset
1. create a new dataset class in data/datasets.py
2. keep the same sample contract
3. update the dataloader construction if needed

--------------------------------------------------------------------------------
RECOMMENDED FIRST TEST
--------------------------------------------------------------------------------

Before a full experiment, run a quick smoke test with small settings:

- num_epochs = 1
- batch_size = 1
- a tiny CSV subset
- optional file checking disabled at first

Verify that:

- dataset loads correctly
- model forward pass works
- one training epoch runs
- checkpoint is saved
- evaluation loads the checkpoint
- prediction saves outputs

--------------------------------------------------------------------------------
NOTES
--------------------------------------------------------------------------------

- The current pipeline is built around paired CT denoising.
- The current model is nafnet_cncl.
- The structure is intentionally modular so future architectures can be added without rewriting the training script.
- Checkpoint loading supports both the refactored full-checkpoint format and older raw state_dict saves.

--------------------------------------------------------------------------------
FUTURE IMPROVEMENTS
--------------------------------------------------------------------------------

Possible next additions:

- resume training from checkpoint_last.pth
- dedicated inference on a single DICOM file
- logging to CSV or TensorBoard
- YAML/JSON config loading
- more architectures in models/
- HU-space evaluation metrics
- better experiment tracking
