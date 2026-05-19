"""Dataset and balanced batch sampler for SEED / SEED-IV DE features.

Expected final sample shape: [T, 5, 62].
"""

import os
import random
from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import BatchSampler, Dataset

from utils import euclidean_alignment_man


SEED_VIDEO_TIME = [235, 233, 206, 238, 185, 195, 237, 216, 265, 237, 235, 233, 235, 238, 206]
SEEDIV_VIDEO_TIME = [42, 23, 49, 32, 22, 40, 38, 52, 36, 42, 12, 27, 54, 42, 64, 35, 17, 44, 35, 12, 28, 28, 43, 34]

SEED_LABELS = [
    [2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0],
    [2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0],
    [2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0],
]

SEEDIV_LABELS = [
    [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
]


def canonical_dataset_name(dataset_name: str) -> str:
    name = dataset_name.lower()
    if name in {"seed", "seed3"}:
        return "seed"
    if name in {"seediv", "seed4", "seed-iv"}:
        return "seediv"
    raise ValueError("dataset_name must be seed or seediv")


def num_classes_for_dataset(dataset_name: str) -> int:
    return 3 if canonical_dataset_name(dataset_name) == "seed" else 4


def get_data_path(data_path: str, session: int) -> List[str]:
    root = data_path.format(session=session)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Data path does not exist: {root}")
    paths = []
    for filename in os.listdir(root):
        if filename.startswith(".") or not filename.lower().endswith(".mat"):
            continue
        full_path = os.path.join(root, filename)
        if os.path.isfile(full_path):
            paths.append(full_path)
    paths = sorted(paths)
    if not paths:
        raise FileNotFoundError(f"No .mat files found in {root}")
    return paths


def get_trial_config(dataset_name: str):
    dataset_name = canonical_dataset_name(dataset_name)
    if dataset_name == "seed":
        return SEED_VIDEO_TIME, SEED_LABELS
    return SEEDIV_VIDEO_TIME, SEEDIV_LABELS


def _extract_from_struct(sample: Dict, struct_key: str):
    if struct_key not in sample:
        return None, None
    struct_obj = sample[struct_key]
    if isinstance(struct_obj, np.ndarray) and struct_obj.dtype == np.object_ and struct_obj.size == 1:
        struct_obj = struct_obj.item()
    feature = getattr(struct_obj, "feature", None)
    label = getattr(struct_obj, "label", None)
    if feature is None or label is None:
        return None, None
    return feature, label


def _extract_feature_and_label(sample: Dict, session: int):
    struct_key = f"dataset_session{session}"
    feature, label = _extract_from_struct(sample, struct_key)
    if feature is not None and label is not None:
        return feature, label

    feature_key = struct_key + ".feature"
    label_key = struct_key + ".label"
    if feature_key in sample and label_key in sample:
        return sample[feature_key], sample[label_key]

    dynamic_feature_key = next((key for key in sample.keys() if key.endswith(".feature")), None)
    dynamic_label_key = next((key for key in sample.keys() if key.endswith(".label")), None)
    if dynamic_feature_key and dynamic_label_key:
        return sample[dynamic_feature_key], sample[dynamic_label_key]

    raise KeyError(f"Cannot find dataset_session{session}.feature / label in mat file")


def _map_frame_labels(frame_labels, dataset_name: str) -> np.ndarray:
    frame_labels = np.asarray(frame_labels).reshape(-1).astype(np.int64)
    if canonical_dataset_name(dataset_name) == "seed" and set(frame_labels.tolist()).issubset({-1, 0, 1}):
        frame_labels = frame_labels + 1
    return frame_labels


def _normalize_minmax(features: np.ndarray) -> np.ndarray:
    features_t = torch.from_numpy(features).float()
    features_min = features_t.amin(dim=0, keepdim=True)
    features_max = features_t.amax(dim=0, keepdim=True)
    return ((features_t - features_min) / torch.clamp(features_max - features_min, min=1e-8)).numpy()


def _normalize_zscore(features: np.ndarray, clip: float = None) -> np.ndarray:
    features_t = torch.from_numpy(features).float()
    mean = features_t.mean(dim=0, keepdim=True)
    std = features_t.std(dim=0, keepdim=True, unbiased=False)
    features_t = (features_t - mean) / torch.clamp(std, min=1e-8)
    if clip is not None and clip > 0:
        features_t = features_t.clamp(-float(clip), float(clip))
    return features_t.numpy()


def _normalize_by_strategy(features: np.ndarray, strategy: str, clip: float = None) -> np.ndarray:
    strategy = (strategy or "subject_minmax").lower()
    if strategy in {"none", "raw"}:
        return features.astype(np.float32)
    if strategy in {"subject", "subject_minmax", "minmax"}:
        return _normalize_minmax(features)
    if strategy in {"subject_zscore", "zscore"}:
        return _normalize_zscore(features)
    if strategy in {"subject_zscore_clip", "zscore_clip"}:
        return _normalize_zscore(features, clip=clip)
    if strategy == "trial_zscore":
        return features.astype(np.float32)
    raise ValueError(f"Unknown normalization strategy: {strategy}")


def resolve_window_stride(time_window: int, stride: int = None, overlap: int = None) -> int:
    if overlap is not None:
        overlap = int(overlap)
        if overlap < 0 or overlap >= time_window:
            raise ValueError(f"overlap must be in [0, time_window), got overlap={overlap}, time_window={time_window}")
        return time_window - overlap

    if stride is None:
        return time_window
    stride = int(stride)
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    return stride


def _window_slice(trial_feature: np.ndarray, time_window: int, stride: int) -> np.ndarray:
    trial_feature = np.asarray(trial_feature).reshape(-1, 310)
    if trial_feature.shape[0] < time_window:
        return np.empty((0, time_window, 310), dtype=np.float32)
    starts = range(0, trial_feature.shape[0] - time_window + 1, stride)
    return np.stack([trial_feature[i : i + time_window] for i in starts]).astype(np.float32)


def _load_subject(
    path: str,
    dataset_name: str,
    session: int,
    time_window: int,
    stride: int,
    subject_id: int,
    normalization: str = "subject_minmax",
    norm_clip: float = None,
):
    trial_lengths, label_table = get_trial_config(dataset_name)
    expected_trial_labels = np.asarray(label_table[int(session) - 1], dtype=np.int64)

    sample = scio.loadmat(path, verify_compressed_data_integrity=False, squeeze_me=True, struct_as_record=False)
    feature, frame_labels = _extract_feature_and_label(sample, session)
    feature = np.asarray(feature)
    if feature.ndim != 2:
        feature = feature.reshape(feature.shape[0], -1)
    if feature.shape[1] != 310:
        raise ValueError(f"{path} feature dim should be 310, got {feature.shape[1]}")

    frame_labels = _map_frame_labels(frame_labels, dataset_name)
    total_frames = sum(trial_lengths)
    if feature.shape[0] != total_frames:
        raise ValueError(f"{path} total frame count mismatch: expected {total_frames}, got {feature.shape[0]}")
    if frame_labels.shape[0] != total_frames:
        raise ValueError(f"{path} label frame count mismatch: expected {total_frames}, got {frame_labels.shape[0]}")

    normalization = (normalization or "subject_minmax").lower()
    feature = _normalize_by_strategy(feature.astype(np.float32), normalization, clip=norm_clip)
    xs, ys, subject_ids, trial_ids = [], [], [], []
    start = 0
    for trial_index, trial_len in enumerate(trial_lengths):
        end = start + trial_len
        trial_feature = feature[start:end]
        if normalization == "trial_zscore":
            trial_feature = _normalize_zscore(trial_feature, clip=norm_clip)
        trial_labels = frame_labels[start:end]
        unique_labels = np.unique(trial_labels)
        if unique_labels.size != 1:
            raise ValueError(f"{path} trial {trial_index} contains non-constant labels: {unique_labels.tolist()}")
        label = int(unique_labels[0])
        expected_label = int(expected_trial_labels[trial_index])
        if label != expected_label:
            raise ValueError(f"{path} trial {trial_index} label mismatch: expected {expected_label}, got {label}")

        windows = _window_slice(trial_feature, time_window, stride)
        if windows.shape[0] > 0:
            # [num_windows, T, 310] -> [num_windows, T, 5, 62]
            xs.append(windows.reshape(windows.shape[0], time_window, 5, 62))
            ys.append(np.full(windows.shape[0], label, dtype=np.int64))
            subject_ids.append(np.full(windows.shape[0], subject_id, dtype=np.int64))
            trial_ids.append(np.full(windows.shape[0], trial_index, dtype=np.int64))
        start = end

    if not xs:
        raise ValueError(f"{path} produced no valid sliding windows")
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(subject_ids, axis=0),
        np.concatenate(trial_ids, axis=0),
    )


class EEGDomainDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        subject_ids: np.ndarray,
        trial_ids: np.ndarray,
        use_ea: bool = False,
        ea_mode: str = "mean_band",
        ea_eps: float = 1e-5,
    ):
        if x.ndim != 4 or x.shape[2:] != (5, 62):
            raise ValueError(f"Expected x shape [N, T, 5, 62], got {x.shape}")
        if use_ea:
            x = self._apply_ea(x.copy(), subject_ids, mode=ea_mode, eps=ea_eps)
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).long()
        self.subject_ids = torch.from_numpy(subject_ids).long()
        self.trial_ids = torch.from_numpy(trial_ids).long()

    @staticmethod
    def _apply_ea(x: np.ndarray, subject_ids: np.ndarray, mode: str, eps: float) -> np.ndarray:
        x_aligned = np.empty_like(x, dtype=np.float32)
        for sid in np.unique(subject_ids):
            mask = subject_ids == sid
            x_aligned[mask] = euclidean_alignment_man(x[mask], mode=mode, eps=eps)
        return x_aligned

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, index: int):
        return {
            "x": self.x[index],
            "y": self.y[index],
            "subject_id": self.subject_ids[index],
            "trial_id": self.trial_ids[index],
        }


def build_eeg_dataset(
    dataset_name: str,
    data_path: str,
    session: int,
    subjects: Sequence[int],
    time_window: int,
    stride: int,
    normalization: str = "subject_minmax",
    norm_clip: float = None,
    use_ea: bool = False,
    ea_mode: str = "mean_band",
    ea_eps: float = 1e-5,
):
    paths = get_data_path(data_path, session)
    if max(subjects) >= len(paths):
        raise IndexError(f"Requested subject {max(subjects)} but only found {len(paths)} .mat files")

    arrays = [
        _load_subject(
            paths[subject],
            dataset_name,
            session,
            time_window,
            stride,
            subject,
            normalization=normalization,
            norm_clip=norm_clip,
        )
        for subject in subjects
    ]
    x = np.concatenate([item[0] for item in arrays], axis=0)
    y = np.concatenate([item[1] for item in arrays], axis=0)
    subject_ids = np.concatenate([item[2] for item in arrays], axis=0)
    trial_ids = np.concatenate([item[3] for item in arrays], axis=0)
    return EEGDomainDataset(
        x,
        y,
        subject_ids,
        trial_ids,
        use_ea=use_ea,
        ea_mode=ea_mode,
        ea_eps=ea_eps,
    )


def build_datasets_for_loso(args, target_subject: int):
    subjects = list(range(args.num_subjects))
    source_subjects = [s for s in subjects if s != target_subject]
    stride = resolve_window_stride(
        time_window=args.time_window,
        stride=getattr(args, "stride", None),
        overlap=getattr(args, "overlap", None),
    )
    common = SimpleNamespace(
        dataset_name=args.dataset_name,
        data_path=args.data_path,
        session=args.session,
        time_window=args.time_window,
        stride=stride,
        normalization=getattr(args, "normalization", "subject_minmax"),
        norm_clip=getattr(args, "norm_clip", None),
        use_ea=getattr(args, "use_ea", False),
        ea_mode=getattr(args, "ea_mode", "mean_band"),
        ea_eps=getattr(args, "ea_eps", 1e-5),
    )
    source_dataset = build_eeg_dataset(
        common.dataset_name,
        common.data_path,
        common.session,
        source_subjects,
        common.time_window,
        common.stride,
        normalization=common.normalization,
        norm_clip=common.norm_clip,
        use_ea=common.use_ea,
        ea_mode=common.ea_mode,
        ea_eps=common.ea_eps,
    )
    target_dataset = build_eeg_dataset(
        common.dataset_name,
        common.data_path,
        common.session,
        [target_subject],
        common.time_window,
        common.stride,
        normalization=common.normalization,
        norm_clip=common.norm_clip,
        use_ea=common.use_ea,
        ea_mode=common.ea_mode,
        ea_eps=common.ea_eps,
    )
    return source_dataset, target_dataset, source_subjects


class SubjectClassBalancedBatchSampler(BatchSampler):
    """Sample batches containing multiple subjects and all/most classes.

    Useful for stable sample-level router load balancing.
    batch_size = subjects_per_batch * classes_per_subject * samples_per_class
    """

    def __init__(
        self,
        dataset: EEGDomainDataset,
        subjects_per_batch: int,
        samples_per_class: int,
        num_classes: int,
        batches_per_epoch: int,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.subjects_per_batch = subjects_per_batch
        self.samples_per_class = samples_per_class
        self.num_classes = num_classes
        self.batches_per_epoch = batches_per_epoch
        self.drop_last = drop_last

        self.index_by_subject_class: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, (sid, y) in enumerate(zip(dataset.subject_ids.tolist(), dataset.y.tolist())):
            self.index_by_subject_class[(int(sid), int(y))].append(idx)
        self.subjects = sorted(set(dataset.subject_ids.tolist()))

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.batches_per_epoch):
            selected_subjects = random.sample(self.subjects, k=min(self.subjects_per_batch, len(self.subjects)))
            batch = []
            for sid in selected_subjects:
                for cls in range(self.num_classes):
                    pool = self.index_by_subject_class.get((sid, cls), [])
                    if not pool:
                        continue
                    replace = len(pool) < self.samples_per_class
                    if replace:
                        batch.extend(random.choices(pool, k=self.samples_per_class))
                    else:
                        batch.extend(random.sample(pool, k=self.samples_per_class))
            if batch or not self.drop_last:
                random.shuffle(batch)
                yield batch

    def __len__(self) -> int:
        return self.batches_per_epoch
