from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pydicom
import torch
from torch.utils.data import Dataset

from data.schemas import NormalizationStats, SampleMeta, DenoiseSample


def dicom_to_hu(ds: pydicom.dataset.FileDataset) -> np.ndarray:
    """
    Convert a DICOM slice to Hounsfield Units using rescale parameters.
    """
    image = ds.pixel_array.astype(np.float32)
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    return image * slope + intercept


def normalize_with_reference(
    input_image: np.ndarray,
    target_image: np.ndarray,
    clip_hu: Optional[tuple[float, float]] = (-1024.0, 1024.0),
) -> tuple[np.ndarray, np.ndarray, NormalizationStats]:
    """
    Normalize both input and target using the input-image mean/std.

    This keeps the noisy and clean pair in the same intensity scale.
    """
    x = input_image.astype(np.float32)
    y = target_image.astype(np.float32)

    if clip_hu is not None:
        x = np.clip(x, clip_hu[0], clip_hu[1])
        y = np.clip(y, clip_hu[0], clip_hu[1])

    mean = float(x.mean())
    std = float(x.std())
    std = max(std, 1e-6)

    x = (x - mean) / std
    y = (y - mean) / std

    return x, y, NormalizationStats(mean=mean, std=std)


class MayoPairedDataset(Dataset):
    """
    Paired CT denoising dataset.

    Each item contains:
    - noisy input image
    - clean target image
    - estimated noise target
    - normalization statistics
    - metadata for traceability and visualization
    """
    REQUIRED_COLUMNS = {"qd_path", "fd_path"}

    def __init__(
        self,
        csv_file: str | Path,
        clip_hu: Optional[tuple[float, float]] = (-1024.0, 1024.0),
        check_files: bool = True,
    ) -> None:
        self.csv_file = Path(csv_file)
        self.clip_hu = clip_hu

        if not self.csv_file.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_file}")

        self.df = pd.read_csv(self.csv_file)
        self._validate_dataframe()

        if check_files:
            self._check_paths_exist()

    def _validate_dataframe(self) -> None:
        """
        Validate the CSV schema and normalize path columns.
        """
        missing = self.REQUIRED_COLUMNS - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        self.df["qd_path"] = self.df["qd_path"].astype(str)
        self.df["fd_path"] = self.df["fd_path"].astype(str)

    def _check_paths_exist(self) -> None:
        """
        Verify that all file paths listed in the CSV exist on disk.
        """
        missing_qd = [p for p in self.df["qd_path"] if not Path(p).exists()]
        missing_fd = [p for p in self.df["fd_path"] if not Path(p).exists()]

        if missing_qd or missing_fd:
            msg = []
            if missing_qd:
                msg.append(f"Missing QD files: {len(missing_qd)}")
            if missing_fd:
                msg.append(f"Missing FD files: {len(missing_fd)}")
            raise FileNotFoundError(" | ".join(msg))

    def __len__(self) -> int:
        return len(self.df)

    def _load_pair(self, idx: int) -> tuple[np.ndarray, np.ndarray, SampleMeta]:
        """
        Load one noisy/clean DICOM pair and build its metadata.
        """
        row = self.df.iloc[idx]

        qd_path = Path(row["qd_path"])
        fd_path = Path(row["fd_path"])

        qd_ds = pydicom.dcmread(str(qd_path))
        fd_ds = pydicom.dcmread(str(fd_path))

        qd_hu = dicom_to_hu(qd_ds)
        fd_hu = dicom_to_hu(fd_ds)

        meta = SampleMeta(
            qd_path=str(qd_path),
            fd_path=str(fd_path),
            patient_id=row["patient_id"] if "patient_id" in row else None,
            thickness=row["thickness"] if "thickness" in row else None,
            instance_number=row["instance_number"] if "instance_number" in row else None,
            qd_shape=tuple(qd_hu.shape),
            fd_shape=tuple(fd_hu.shape),
        )

        return qd_hu, fd_hu, meta

    def __getitem__(self, idx: int) -> DenoiseSample:
        """
        Return one denoising sample in a structured format.
        """
        qd_hu, fd_hu, meta = self._load_pair(idx)

        qd_norm, fd_norm, stats = normalize_with_reference(
            input_image=qd_hu,
            target_image=fd_hu,
            clip_hu=self.clip_hu,
        )

        noise = qd_norm - fd_norm

        noisy_tensor = torch.from_numpy(qd_norm).float().unsqueeze(0)
        clean_tensor = torch.from_numpy(fd_norm).float().unsqueeze(0)
        noise_tensor = torch.from_numpy(noise).float().unsqueeze(0)

        return DenoiseSample(
            noisy=noisy_tensor,
            clean=clean_tensor,
            noise=noise_tensor,
            norm_stats=stats,
            meta=meta,
        )