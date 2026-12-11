import os
import gc
import math
import json
import random
import shutil
import hashlib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader, Sampler
from google.colab import drive
from IPython.display import display

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
PRE = ROOT / "Preprocessed_Training"
DATA = ROOT / "Model_Training"

OUT = DATA / "Fair_STMoE_Training"
LOCAL = Path("/content/Fair_STMoE_Cache")

OUT.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)

SEED = 42
T1_SIZE = 96
FMRI_SIZE = 32
TIMEPOINTS = 128
FEATURE_DIM = 128
TUBELET_SIZE = 4

EPOCHS_STAGE1 = 40
EPOCHS_STAGE2 = 50

BATCH_STAGE1 = 8
BATCH_STAGE2 = 4

LR_STAGE1 = 3e-4
LR_STAGE2 = 1e-4

WEIGHT_DECAY = 1e-4
FAIRNESS_WEIGHT = 0.10
AUXILIARY_WEIGHT = 0.25
MODALITY_DROPOUT = 0.30

PATIENCE = 10
RESUME = True
VERIFY_CACHE_HASHES = True

MODEL_VERSION = "Fair_STMoE_ConvNeXt_TemporalTransformer_v1"

assert torch.cuda.is_available(), (
    "GPU unavailable. Select Runtime > Change runtime type > GPU."
)

DEVICE = torch.device("cuda")

torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("high")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

print("=" * 70)
print("GPU TRAINING ENVIRONMENT")
print("=" * 70)
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("GPU Memory:", round(
    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
), "GiB")

def atomic_copy(source, destination):

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = destination.with_name(
        destination.name + ".part"
    )

    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)

def save_json(data, destination):

    destination = Path(destination)

    temporary = destination.with_name(
        destination.name + ".part"
    )

    with open(temporary, "w") as f:
        json.dump(data, f, indent=2)

    os.replace(temporary, destination)

def save_csv(frame, destination):

    destination = Path(destination)

    temporary = destination.with_name(
        destination.name + ".part"
    )

    frame.to_csv(temporary, index=False)
    os.replace(temporary, destination)

def save_checkpoint(state, destination):

    destination = Path(destination)

    temporary = LOCAL / (destination.name + ".tmp")

    torch.save(state, temporary)

    atomic_copy(temporary, destination)

    temporary.unlink(missing_ok=True)

def read_csv(path):

    return pd.read_csv(
        path,
        dtype={"Participant_ID": str},
        keep_default_na=False
    )

with open(DATA / "CPU_Preparation_Complete.json") as f:
    verification = json.load(f)
assert verification["Status"] == "Completed"
assert verification["Participant_Leakage_Audit"] == "Passed"
assert verification["Exact_Input_Duplicate_Audit"] == "Passed"
with open(DATA / "Input_Configuration.json") as f:

    input_config = json.load(f)

assert input_config["T1_Size"] == T1_SIZE
assert input_config["fMRI_Size"] == FMRI_SIZE
assert input_config["Timepoints"] == TIMEPOINTS
assert input_config["Expected_TR"] == 2.0
assert input_config["Discard_Volumes"] == 5

cached = read_csv(
    DATA / "Development_Input_Manifest.csv"
)

sessions = read_csv(
    DATA / "Development_Session_Manifest.csv"
)

participants = read_csv(
    PRE / "Splits/Participant_Splits.csv"
)

assert len(cached) == 2068
assert len(sessions) == 1293
assert len(participants) == 1025

assert set(cached.Split) == {"Train", "Validation"}
assert set(sessions.Split) == {"Train", "Validation"}

assert set(cached.Dataset) == {"IXI", "Dallas_Lifespan"}
assert set(sessions.Dataset) == {"IXI", "Dallas_Lifespan"}

assert cached.Drive_Input.is_unique
assert cached.Processed_File.is_unique

assert not participants.duplicated(
    ["Dataset", "Participant_ID"]
).any()

print("\nCPU preparation verification: PASSED")

leakage_records = []

for dataset in ["IXI", "Dallas_Lifespan"]:

    subset = participants[
        participants.Dataset == dataset
    ]

    ids = {
        split: set(
            subset.loc[
                subset.Split == split, "Participant_ID"
            ]
        )
        for split in ["Train", "Validation", "Test"]
    }

    overlaps = {
        "Train_Validation": len(
            ids["Train"] & ids["Validation"]
        ),
        "Train_Test": len(
            ids["Train"] & ids["Test"]
        ),
        "Validation_Test": len(
            ids["Validation"] & ids["Test"]
        )
    }

    assert sum(overlaps.values()) == 0

    leakage_records.append({
        "Dataset": dataset,
        **overlaps,
        "Status": "Passed"
    })

for frame in [cached, sessions]:

    check = frame.merge(
        participants[[
            "Dataset", "Participant_ID", "Split"
        ]],
        on=["Dataset", "Participant_ID"],
        suffixes=("", "_Official"),
        how="left",
        validate="many_to_one"
    )

    assert check.Split_Official.notna().all()
    assert (check.Split == check.Split_Official).all()

    assert frame.Age.between(18, 110).all()
    assert frame.Sex.isin(["Male", "Female"]).all()

cached["Global_ID"] = (
    cached.Dataset + "::" + cached.Participant_ID
)

duplicate_check = (
    cached.groupby(["Modality", "Fingerprint"])
    .agg(
        Participants=("Global_ID", "nunique"),
        Splits=("Split", "nunique")
    )
)

assert not (
    (duplicate_check.Participants > 1) |
    (duplicate_check.Splits > 1)
).any()

assert not sessions.duplicated([
    "Dataset", "Participant_ID", "Session"
]).any()

lookup = cached.set_index("Drive_Input")

for row in sessions.itertuples(index=False):

    for column, modality in [
        ("Drive_T1", "T1"),
        ("Drive_fMRI", "Resting_fMRI")
    ]:

        path = getattr(row, column)

        if not path:
            continue

        source = lookup.loc[path]

        assert source.Dataset == row.Dataset
        assert source.Participant_ID == row.Participant_ID
        assert source.Session == row.Session
        assert source.Split == row.Split
        assert source.Modality == modality
        assert source.Sex == row.Sex
        assert np.isclose(source.Age, row.Age)

assert sessions.groupby(
    ["Dataset", "Participant_ID"]
).Sex.nunique().max() == 1

save_csv(
    pd.DataFrame(leakage_records),
    OUT / "Training_Leakage_Audit.csv"
)

print("Participant leakage: PASSED")
print("Exact duplicate audit: PASSED")
print("Multimodal pairing audit: PASSED")
print("Test/external isolation: PASSED")

print("\n========== RESTORING MRI INPUT CACHE ==========")

required_bytes = sum(
    int(row.Output_Bytes)
    for row in cached.itertuples(index=False)
    if not (LOCAL / Path(row.Drive_Input).name).exists()
)

assert shutil.disk_usage(LOCAL).free > required_bytes + 1024**3, (
    "Insufficient local disk space."
)

local_paths = {}

for row in tqdm(
    cached.itertuples(index=False),
    total=len(cached),
    desc="Restoring verified inputs"
):

    source = Path(row.Drive_Input)

    assert source.parent == DATA / "Input_Cache"
    assert source.is_file()
    assert source.stat().st_size == int(row.Output_Bytes)

    destination = LOCAL / source.name

    if (
        not destination.exists()
        or destination.stat().st_size != int(row.Output_Bytes)
    ):

        atomic_copy(source, destination)

    def verify_local(path):

        array = np.load(
            path, mmap_mode="r", allow_pickle=False
        )

        shape = (
            (1, T1_SIZE, T1_SIZE, T1_SIZE)
            if row.Modality == "T1"
            else (
                TIMEPOINTS, 1,
                FMRI_SIZE, FMRI_SIZE, FMRI_SIZE
            )
        )

        if array.shape != shape or array.dtype != np.float16:
            return False

        if not np.isfinite(array).all():
            return False

        if VERIFY_CACHE_HASHES:

            fingerprint = hashlib.sha256(
                np.ascontiguousarray(array).tobytes()
            ).hexdigest()

            if fingerprint != row.Fingerprint:
                return False

        return True

    if not verify_local(destination):

        atomic_copy(source, destination)

        assert verify_local(destination), (
            f"Input integrity failure: {source}"
        )

    local_paths[str(source)] = str(destination)

sessions["T1_Local"] = sessions.Drive_T1.map(
    local_paths
).fillna("")

sessions["fMRI_Local"] = sessions.Drive_fMRI.map(
    local_paths
).fillna("")

assert (
    sessions.T1_Local.ne("") |
    sessions.fMRI_Local.ne("")
).all()

assert (
    sessions.Drive_T1.ne("") ==
    sessions.T1_Local.ne("")
).all()

assert (
    sessions.Drive_fMRI.ne("") ==
    sessions.fMRI_Local.ne("")
).all()

print("\nAll 2,068 MRI inputs restored successfully.")
print("Training data will be read from local Colab storage.")

class BrainAgeDataset(Dataset):

    def __init__(self, frame, stage):

        self.frame = frame.reset_index(drop=True)
        self.stage = stage

    def __len__(self):

        return len(self.frame)

    def __getitem__(self, index):

        row = self.frame.iloc[index]

        has_t1 = bool(row.T1_Local)
        has_fmri = bool(row.fMRI_Local)

        t1 = (
            torch.from_numpy(
                np.load(row.T1_Local, allow_pickle=False)
            )
            if has_t1 else
            torch.zeros(
                1, T1_SIZE, T1_SIZE, T1_SIZE,
                dtype=torch.float16
            )
        )

        if self.stage == 1:

            fmri = torch.zeros(
                1, dtype=torch.float16
            )

        else:

            fmri = (
                torch.from_numpy(
                    np.load(
                        row.fMRI_Local,
                        allow_pickle=False
                    )
                )
                if has_fmri else
                torch.zeros(
                    TIMEPOINTS, 1,
                    FMRI_SIZE, FMRI_SIZE, FMRI_SIZE,
                    dtype=torch.float16
                )
            )

        return {
            "T1": t1,
            "fMRI": fmri,
            "Mask": torch.tensor(
                [has_t1, has_fmri],
                dtype=torch.bool
            ),
            "Age": torch.tensor(
                row.Age, dtype=torch.float32
            ),
            "Sex": torch.tensor(
                0 if row.Sex == "Male" else 1,
                dtype=torch.long
            ),
            "ID": row.Participant_ID,
            "Session": row.Session
        }

class BalancedParticipantBatchSampler(Sampler):

    def __init__(self, frame, batch_size, seed):

        assert batch_size % 2 == 0

        self.batch_size = batch_size
        self.seed = seed
        self.num_batches = math.ceil(
            len(frame) / batch_size
        )

        frame = frame.reset_index(drop=True)

        self.groups = {}

        for sex in ["Male", "Female"]:

            subset = frame[
                frame.Sex == sex
            ]

            indices = subset.index.to_numpy()

            session_counts = subset.groupby(
                "Participant_ID"
            ).size()

            weights = subset.Participant_ID.map(
                lambda sid: 1.0 / session_counts[sid]
            ).to_numpy()

            weights = weights / weights.sum()

            assert len(indices) > 0

            self.groups[sex] = (
                indices, weights
            )

    def __len__(self):

        return self.num_batches

    def __iter__(self):

        rng = np.random.default_rng(self.seed)

        for _ in range(self.num_batches):

            batch = []

            for sex in ["Male", "Female"]:

                indices, probabilities = self.groups[sex]

                chosen = rng.choice(
                    indices,
                    size=self.batch_size // 2,
                    replace=True,
                    p=probabilities
                )

                batch.extend(chosen.tolist())

            rng.shuffle(batch)

            yield batch

def make_loader(
    frame, stage, batch_size,
    training=False, epoch=0
):

    dataset = BrainAgeDataset(frame, stage)

    if training and stage == 2:

        sampler = BalancedParticipantBatchSampler(
            frame,
            batch_size,
            SEED + epoch
        )

        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=0,
            pin_memory=True
        )

    generator = torch.Generator()
    generator.manual_seed(SEED + epoch)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        generator=generator,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

class ChannelLayerNorm3D(nn.Module):

    def __init__(self, channels):

        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):

        x = x.permute(0, 2, 3, 4, 1)

        x = self.norm(x)

        return x.permute(
            0, 4, 1, 2, 3
        ).contiguous()

class ConvNeXt3DBlock(nn.Module):

    def __init__(self, channels, expansion=4):

        super().__init__()

        self.depthwise = nn.Conv3d(
            channels,
            channels,
            kernel_size=5,
            padding=2,
            groups=channels
        )

        self.norm = nn.LayerNorm(channels)

        self.expand = nn.Linear(
            channels,
            expansion * channels
        )

        self.project = nn.Linear(
            expansion * channels,
            channels
        )

        self.layer_scale = nn.Parameter(
            torch.ones(channels) * 1e-2
        )

    def forward(self, x):

        residual = x

        x = self.depthwise(x)

        x = x.permute(
            0, 2, 3, 4, 1
        )

        x = self.norm(x)
        x = self.expand(x)
        x = F.gelu(x)
        x = self.project(x)

        x = x * self.layer_scale

        x = x.permute(
            0, 4, 1, 2, 3
        ).contiguous()

        return residual + x

class StructuralConvNeXt(nn.Module):

    def __init__(self):

        super().__init__()

        channels = [24, 48, 96, 128]
        depths = [1, 2, 2, 1]

        self.stem = nn.Sequential(
            nn.Conv3d(
                1, channels[0],
                kernel_size=4,
                stride=4
            ),
            ChannelLayerNorm3D(channels[0])
        )

        stages = []

        for index, (width, depth) in enumerate(
            zip(channels, depths)
        ):

            if index > 0:

                stages.append(
                    nn.Sequential(
                        ChannelLayerNorm3D(
                            channels[index - 1]
                        ),
                        nn.Conv3d(
                            channels[index - 1],
                            width,
                            kernel_size=2,
                            stride=2
                        )
                    )
                )

            stages.extend([
                ConvNeXt3DBlock(width)
                for _ in range(depth)
            ])

        self.stages = nn.Sequential(*stages)

        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool3d((2, 2, 2)),
            nn.Flatten(),
            nn.Linear(128 * 8, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM),
            nn.GELU(),
            nn.Dropout(0.10)
        )

    def forward(self, x):

        x = self.stem(x)
        x = self.stages(x)

        return self.projection(x)

class FunctionalTransformer(nn.Module):

    def __init__(self):

        super().__init__()

        assert TIMEPOINTS % TUBELET_SIZE == 0

        self.num_tokens = (
            TIMEPOINTS // TUBELET_SIZE
        )

        self.spatial_encoder = nn.Sequential(

            nn.Conv3d(
                TUBELET_SIZE, 16,
                kernel_size=4,
                stride=4
            ),
            nn.GroupNorm(4, 16),
            nn.GELU(),

            nn.Conv3d(
                16, 32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.GroupNorm(4, 32),
            nn.GELU(),

            ConvNeXt3DBlock(32),

            nn.Conv3d(
                32, 48,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.GroupNorm(4, 48),
            nn.GELU(),

            nn.AdaptiveAvgPool3d((2, 2, 2)),
            nn.Flatten(),

            nn.Linear(48 * 8, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM)
        )

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, FEATURE_DIM)
        )

        self.position = nn.Parameter(
            torch.randn(
                1,
                self.num_tokens + 1,
                FEATURE_DIM
            ) * 0.02
        )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=FEATURE_DIM,
            nhead=4,
            dim_feedforward=FEATURE_DIM * 3,
            dropout=0.10,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=3,
            enable_nested_tensor=False
        )

        self.norm = nn.LayerNorm(FEATURE_DIM)

    def forward(self, x):

        b, t, c, d, h, w = x.shape

        assert t == TIMEPOINTS
        assert c == 1

        x = x.reshape(
            b * self.num_tokens,
            TUBELET_SIZE,
            d, h, w
        )

        x = self.spatial_encoder(x)

        x = x.reshape(
            b, self.num_tokens, FEATURE_DIM
        )

        cls = self.cls_token.expand(
            b, -1, -1
        ).to(x.dtype)

        x = torch.cat(
            [cls, x], dim=1
        )

        x = x + self.position.to(x.dtype)

        x = self.temporal_encoder(x)

        return self.norm(x[:, 0])

def regression_head():

    return nn.Sequential(
        nn.Linear(FEATURE_DIM, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(64, 1)
    )

class Stage1Model(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = StructuralConvNeXt()
        self.head = regression_head()

    def forward(self, t1, fmri=None, mask=None):

        prediction = self.head(
            self.encoder(t1)
        ).squeeze(-1)

        return prediction, None, None

class FairSTMoE(nn.Module):

    def __init__(self):

        super().__init__()

        self.structural = StructuralConvNeXt()
        self.functional = FunctionalTransformer()

        self.structural_head = regression_head()
        self.functional_head = regression_head()

        self.router = nn.Sequential(
            nn.Linear(
                FEATURE_DIM * 2 + 2, 128
            ),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 2)
        )

    def forward(self, t1, fmri, mask):

        assert mask.any(dim=1).all()

        b = len(mask)

        structural = t1.new_zeros(
            b, FEATURE_DIM
        )

        functional = t1.new_zeros(
            b, FEATURE_DIM
        )

        t1_indices = torch.where(mask[:, 0])[0]
        fmri_indices = torch.where(mask[:, 1])[0]

        if len(t1_indices):

            features = self.structural(
                t1[t1_indices]
            )

            structural = structural.index_copy(
                0, t1_indices,
                features.to(structural.dtype)
            )

        if len(fmri_indices):

            features = self.functional(
                fmri[fmri_indices]
            )

            functional = functional.index_copy(
                0, fmri_indices,
                features.to(functional.dtype)
            )

        experts = torch.cat([
            self.structural_head(structural),
            self.functional_head(functional)
        ], dim=1)

        active = mask.clone()

        if self.training:

            drop = (
                mask.all(dim=1) &
                (
                    torch.rand(
                        b, device=mask.device
                    ) < MODALITY_DROPOUT
                )
            )

            indices = torch.where(drop)[0]

            choice = torch.randint(
                0, 2,
                (len(indices),),
                device=mask.device
            )

            active[indices, choice] = False

        router_input = torch.cat([
            structural * active[:, 0:1],
            functional * active[:, 1:2],
            active.to(structural.dtype)
        ], dim=1)

        logits = self.router(
            router_input
        ).float()

        logits = logits.masked_fill(
            ~active, -1e4
        )

        weights = torch.softmax(
            logits, dim=1
        )

        prediction = (
            weights * experts.float()
        ).sum(dim=1)

        return prediction, experts, weights

def loss_function(
    prediction, experts, mask,
    target, sex, stage
):

    prediction = prediction.float()

    main = F.smooth_l1_loss(
        prediction,
        target,
        beta=0.20
    )

    fairness = main.new_zeros(())
    auxiliary = main.new_zeros(())

    if stage == 2:

        error = (
            prediction - target
        ).abs()

        male = sex == 0
        female = sex == 1

        if male.any() and female.any():

            fairness = (
                error[male].mean() -
                error[female].mean()
            ).abs()

        expanded_target = target[:, None].expand_as(
            experts
        )

        auxiliary = F.smooth_l1_loss(
            experts.float()[mask],
            expanded_target[mask],
            beta=0.20
        )

    total = (
        main +
        FAIRNESS_WEIGHT * fairness +
        AUXILIARY_WEIGHT * auxiliary
    )

    return total, main, fairness, auxiliary

def calculate_metrics(
    frame,
    prediction_column="Predicted_Age"
):

    frame = frame.dropna(
        subset=[prediction_column]
    ).copy()

    if frame.empty:
        return {}

    age = frame.Age.to_numpy(dtype=float)

    predicted = frame[
        prediction_column
    ].to_numpy(dtype=float)

    assert np.isfinite(age).all()
    assert np.isfinite(predicted).all()

    error = predicted - age

    counts = frame.groupby(
        "Participant_ID"
    ).size()

    weights = frame.Participant_ID.map(
        lambda sid: 1 / counts[sid]
    ).to_numpy(dtype=float)

    weights /= weights.sum()

    mae = np.sum(
        weights * np.abs(error)
    )

    mse = np.sum(
        weights * error**2
    )

    rmse = np.sqrt(mse)

    age_mean = np.sum(weights * age)
    pred_mean = np.sum(weights * predicted)

    age_variance = np.sum(
        weights * (age - age_mean)**2
    )

    pred_variance = np.sum(
        weights * (predicted - pred_mean)**2
    )

    covariance = np.sum(
        weights *
        (age - age_mean) *
        (predicted - pred_mean)
    )

    pearson = (
        covariance /
        np.sqrt(age_variance * pred_variance)
        if age_variance > 0 and pred_variance > 0
        else np.nan
    )

    metrics = {
        "Participants": frame.Participant_ID.nunique(),
        "Sessions": len(frame),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(
            1 - mse / age_variance
        ) if age_variance > 0 else np.nan,
        "Pearson_r": float(pearson),
        "BAG_Bias": float(
            np.sum(weights * error)
        )
    }

    frame["Absolute_Error"] = np.abs(error)
    frame["Signed_Error"] = error

    individual = (
        frame.groupby([
            "Participant_ID", "Sex"
        ])
        .agg(
            MAE=("Absolute_Error", "mean"),
            Bias=("Signed_Error", "mean")
        )
        .reset_index()
    )

    for sex in ["Male", "Female"]:

        subset = individual[
            individual.Sex == sex
        ]

        metrics[f"{sex}_N"] = len(subset)

        metrics[f"{sex}_MAE"] = (
            float(subset.MAE.mean())
            if len(subset) else np.nan
        )

        metrics[f"{sex}_Bias"] = (
            float(subset.Bias.mean())
            if len(subset) else np.nan
        )

    metrics["Sex_MAE_Gap"] = abs(
        metrics["Male_MAE"] -
        metrics["Female_MAE"]
    )

    metrics["Sex_Bias_Gap"] = abs(
        metrics["Male_Bias"] -
        metrics["Female_Bias"]
    )

    return metrics

def move_batch(batch):

    return (
        batch["T1"].to(
            DEVICE, non_blocking=True
        ),
        batch["fMRI"].to(
            DEVICE, non_blocking=True
        ),
        batch["Mask"].to(
            DEVICE, non_blocking=True
        ),
        batch["Age"].to(
            DEVICE, non_blocking=True
        ),
        batch["Sex"].to(
            DEVICE, non_blocking=True
        )
    )

@torch.inference_mode()
def validate(
    model, loader,
    age_mean, age_std,
    stage
):

    model.eval()

    records = []
    losses = []

    for batch in tqdm(
        loader, desc="Validation", leave=False
    ):

        t1, fmri, mask, age, sex = move_batch(batch)

        target = (
            age - age_mean
        ) / age_std

        with torch.amp.autocast(
            "cuda", dtype=torch.float16
        ):

            pred, experts, weights = model(
                t1, fmri, mask
            )

        validation_loss = F.smooth_l1_loss(
            pred.float(), target,
            beta=0.20,
            reduction="none"
        )

        losses.extend(
            validation_loss.cpu().tolist()
        )

        pred = (
            pred.float().cpu().numpy() *
            age_std + age_mean
        )

        if stage == 2:

            experts = (
                experts.float().cpu().numpy() *
                age_std + age_mean
            )

            weights = weights.float().cpu().numpy()

        for index, sid in enumerate(batch["ID"]):

            actual = float(batch["Age"][index])

            record = {
                "Participant_ID": sid,
                "Session": batch["Session"][index],
                "Age": actual,
                "Sex": (
                    "Female"
                    if batch["Sex"][index] == 1
                    else "Male"
                ),
                "Predicted_Age": float(pred[index]),
                "Brain_Age_Gap": float(
                    pred[index] - actual
                ),
                "Has_T1": bool(batch["Mask"][index, 0]),
                "Has_fMRI": bool(batch["Mask"][index, 1])
            }

            if stage == 2:

                record.update({
                    "Structural_Prediction": (
                        float(experts[index, 0])
                        if record["Has_T1"] else np.nan
                    ),
                    "Functional_Prediction": (
                        float(experts[index, 1])
                        if record["Has_fMRI"] else np.nan
                    ),
                    "Structural_Weight": float(
                        weights[index, 0]
                    ),
                    "Functional_Weight": float(
                        weights[index, 1]
                    )
                })

            records.append(record)

    predictions = pd.DataFrame(records)

    metrics = calculate_metrics(predictions)

    predictions["Validation_Loss"] = losses

    metrics["Validation_Loss"] = float(
        predictions.groupby("Participant_ID")
        .Validation_Loss.mean().mean()
    )

    assert np.isfinite(metrics["MAE"])

    return metrics, predictions

def model_fingerprint(state):

    digest = hashlib.sha256()

    for name, value in sorted(state.items()):

        digest.update(name.encode())

        digest.update(
            value.detach().cpu()
            .contiguous().numpy().tobytes()
        )

    return digest.hexdigest()


def train_stage(
    model, stage, dataset,
    epochs, batch_size, learning_rate,
    transferred_fingerprint=""
):

    folder = OUT / f"Stage_{stage}_{dataset}"
    folder.mkdir(exist_ok=True)

    train = sessions[
        (sessions.Dataset == dataset) &
        (sessions.Split == "Train")
    ].reset_index(drop=True)

    val = sessions[
        (sessions.Dataset == dataset) &
        (sessions.Split == "Validation")
    ].reset_index(drop=True)

    expected = (
        (393, 84, 393, 84)
        if stage == 1
        else (325, 70, 668, 148)
    )

    assert (
        train.Participant_ID.nunique(),
        val.Participant_ID.nunique(),
        len(train),
        len(val)
    ) == expected

    assert not (
        set(train.Participant_ID) &
        set(val.Participant_ID)
    )

    if stage == 1:
        assert train.T1_Local.ne("").all()
        assert val.T1_Local.ne("").all()

    participant_age = train.groupby(
        "Participant_ID"
    ).Age.mean()

    age_mean = float(
        participant_age.mean()
    )

    age_std = float(
        participant_age.std(ddof=0)
    )

    assert age_std > 0

    config = {
        "Architecture": MODEL_VERSION,
        "Stage": stage,
        "Dataset": dataset,
        "Epochs": epochs,
        "Batch_Size": batch_size,
        "Learning_Rate": learning_rate,
        "Weight_Decay": WEIGHT_DECAY,
        "Patience": PATIENCE,
        "Seed": SEED,
        "T1_Size": T1_SIZE,
        "fMRI_Size": FMRI_SIZE,
        "Timepoints": TIMEPOINTS,
        "Tubelet_Size": TUBELET_SIZE,
        "Feature_Dimension": FEATURE_DIM,
        "Age_Mean": age_mean,
        "Age_STD": age_std,
        "Fairness_Weight": (
            FAIRNESS_WEIGHT if stage == 2 else 0
        ),
        "Auxiliary_Weight": (
            AUXILIARY_WEIGHT if stage == 2 else 0
        ),
        "Modality_Dropout": (
            MODALITY_DROPOUT if stage == 2 else 0
        ),
        "Training_Participants": expected[0],
        "Validation_Participants": expected[1],
        "Training_Sessions": expected[2],
        "Validation_Sessions": expected[3],
        "Transferred_Encoder": transferred_fingerprint
    }

    signature_text = (
        json.dumps(config, sort_keys=True) +
        cached.loc[
            cached.Dataset == dataset,
            [
                "Participant_ID", "Session", "Age", "Sex",
                "Split", "Modality", "Fingerprint"
            ]
        ].sort_values(
            ["Participant_ID", "Session", "Modality"]
        ).to_csv(index=False)
    )

    signature = hashlib.sha256(
        signature_text.encode()
    ).hexdigest()

    model = model.to(DEVICE)

    if stage == 2:

        structural_params = list(
            model.structural.parameters()
        )

        structural_ids = {
            id(p) for p in structural_params
        }

        remaining_params = [
            p for p in model.parameters()
            if id(p) not in structural_ids
        ]

        parameter_groups = [
            {
                "params": structural_params,
                "lr": learning_rate * 0.3
            },
            {
                "params": remaining_params,
                "lr": learning_rate
            }
        ]

    else:

        parameter_groups = model.parameters()

    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    scaler = torch.amp.GradScaler("cuda")

    last_path = folder / "Last_Checkpoint.pt"
    best_path = folder / "Best_Model.pt"

    history = []
    best_mae = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    start_epoch = 1

    if RESUME and last_path.exists():

        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False
        )

        assert checkpoint["Signature"] == signature, (
            "Checkpoint configuration differs. "
            "Use a new output directory for a new experiment."
        )

        model.load_state_dict(
            checkpoint["Model"]
        )

        optimizer.load_state_dict(
            checkpoint["Optimizer"]
        )

        scheduler.load_state_dict(
            checkpoint["Scheduler"]
        )

        scaler.load_state_dict(
            checkpoint["Scaler"]
        )

        history = checkpoint["History"]
        best_mae = checkpoint["Best_MAE"]
        best_epoch = checkpoint["Best_Epoch"]
        best_state = checkpoint["Best_State"]
        stale = checkpoint["Stale"]

        start_epoch = checkpoint["Epoch"] + 1

        del checkpoint

        print("Resuming at epoch:", start_epoch)

    save_json(
        config,
        folder / "Configuration.json"
    )

    val_loader = make_loader(
        val, stage, batch_size
    )

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 70)
    print(f"STAGE {stage}: {dataset}")
    print("=" * 70)

    print("Training participants:", expected[0])
    print("Validation participants:", expected[1])
    print("Training sessions:", expected[2])
    print("Validation sessions:", expected[3])
    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")
    print("Training age mean:", round(age_mean, 4))
    print("Training age SD:", round(age_std, 4))

    save_json({
        "Total_Parameters": total_parameters,
        "Trainable_Parameters": trainable_parameters
    }, folder / "Model_Parameters.json")

    for epoch in range(
        start_epoch, epochs + 1
    ):

        if stale >= PATIENCE:
            break

        seed_everything(
            SEED + epoch + stage * 1000
        )

        train_loader = make_loader(
            train,
            stage,
            batch_size,
            training=True,
            epoch=epoch
        )

        model.train()

        running = np.zeros(4)
        sampled = 0

        progress = tqdm(
            train_loader,
            desc=f"Stage {stage} | Epoch {epoch}/{epochs}"
        )

        for batch in progress:

            t1, fmri, mask, age, sex = move_batch(batch)

            target = (
                age - age_mean
            ) / age_std

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.amp.autocast(
                "cuda", dtype=torch.float16
            ):

                pred, experts, weights = model(
                    t1, fmri, mask
                )

                losses = loss_function(
                    pred, experts, mask,
                    target, sex, stage
                )

                loss = losses[0]

            assert torch.isfinite(loss), (
                "Non-finite loss encountered."
            )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            n = len(age)

            running += np.array([
                value.detach().float().item()
                for value in losses
            ]) * n

            sampled += n

            progress.set_postfix(
                Loss=f"{running[0]/sampled:.4f}",
                Fair=f"{running[2]/sampled:.4f}",
                GPU=f"{torch.cuda.memory_allocated()/1024**3:.2f}GB"
            )

        running /= sampled

        metrics, predictions = validate(
            model,
            val_loader,
            age_mean,
            age_std,
            stage
        )

        scheduler.step(
            metrics["MAE"]
        )

        record = {
            "Epoch": epoch,
            "Train_Loss": running[0],
            "Train_Regression_Loss": running[1],
            "Train_Fairness_Loss": running[2],
            "Train_Auxiliary_Loss": running[3],
            "Learning_Rate": optimizer.param_groups[-1]["lr"],
            **{
                f"Val_{key}": value
                for key, value in metrics.items()
            }
        }

        history.append(record)

        print(
            f"\nEpoch {epoch:02d} | "
            f"MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"R2: {metrics['R2']:.4f} | "
            f"Sex gap: {metrics['Sex_MAE_Gap']:.4f}"
        )

        improved = metrics["MAE"] < best_mae

        if improved:

            best_mae = metrics["MAE"]
            best_epoch = epoch
            stale = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:

            stale += 1

        save_checkpoint({
            "Model": model.state_dict(),
            "Optimizer": optimizer.state_dict(),
            "Scheduler": scheduler.state_dict(),
            "Scaler": scaler.state_dict(),
            "Epoch": epoch,
            "History": history,
            "Best_MAE": best_mae,
            "Best_Epoch": best_epoch,
            "Best_State": best_state,
            "Stale": stale,
            "Signature": signature,
            "Config": config
        }, last_path)

        if improved:

            save_checkpoint({
                "Model": best_state,
                "Epoch": best_epoch,
                "Validation_Metrics": metrics,
                "Config": config,
                "Signature": signature
            }, best_path)

            save_csv(
                predictions,
                folder / "Best_Validation_Predictions.csv"
            )

            print("Best validation checkpoint saved to Drive.")

        save_csv(
            pd.DataFrame(history),
            folder / "Training_History.csv"
        )

        if stale >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}."
            )

            break

    assert best_state is not None

    model.load_state_dict(best_state)

    metrics, predictions = validate(
        model,
        val_loader,
        age_mean,
        age_std,
        stage
    )

    save_checkpoint({
        "Model": best_state,
        "Epoch": best_epoch,
        "Validation_Metrics": metrics,
        "Config": config,
        "Signature": signature
    }, best_path)

    save_csv(
        predictions,
        folder / "Best_Validation_Predictions.csv"
    )

    save_csv(
        pd.DataFrame(history),
        folder / "Training_History.csv"
    )

    evaluations = [{
        "Evaluation_Mode": (
            "Structural"
            if stage == 1
            else "MoE_All_Available_Sessions"
        ),
        **metrics
    }]

    if stage == 2:

        paired = predictions[
            predictions.Has_T1 &
            predictions.Has_fMRI
        ].copy()

        assert len(paired) == 138

        for mode, column in [
            (
                "Structural_Expert_Paired",
                "Structural_Prediction"
            ),
            (
                "Functional_Expert_Paired",
                "Functional_Prediction"
            ),
            (
                "Multimodal_MoE_Paired",
                "Predicted_Age"
            )
        ]:

            evaluations.append({
                "Evaluation_Mode": mode,
                **calculate_metrics(
                    paired, column
                )
            })

        routing = (
            paired.groupby([
                "Participant_ID", "Sex"
            ])[[
                "Structural_Weight",
                "Functional_Weight"
            ]]
            .mean()
            .reset_index()
            .groupby("Sex")[[
                "Structural_Weight",
                "Functional_Weight"
            ]]
            .mean()
        )

        routing.to_csv(
            folder / "Validation_Expert_Routing.csv"
        )

        print("\nEXPERT ROUTING BY SEX")
        display(routing.round(4))

    evaluation = pd.DataFrame(evaluations)

    save_csv(
        evaluation,
        folder / "Final_Validation_Metrics.csv"
    )

    save_csv(
        predictions,
        folder / "Final_Validation_Predictions.csv"
    )

    print("\n========== BEST VALIDATION RESULTS ==========")
    print("Best epoch:", best_epoch)

    display(evaluation.round(4))


    save_json({
        "Status": "Completed",
        "Best_Epoch": best_epoch,
        "Best_Validation_MAE": float(metrics["MAE"]),
        "Completed_Epochs": len(history),
        "Participant_Leakage": 0,
        "Test_Evaluated": False,
        "External_Evaluated": False
    }, folder / "Training_Complete.json")

    return model, evaluation

seed_everything(SEED)

stage1 = Stage1Model()

stage1, results_stage1 = train_stage(
    model=stage1,
    stage=1,
    dataset="IXI",
    epochs=EPOCHS_STAGE1,
    batch_size=BATCH_STAGE1,
    learning_rate=LR_STAGE1
)

encoder_weights = {
    key: value.detach().cpu().clone()
    for key, value in stage1.encoder.state_dict().items()
}

encoder_hash = model_fingerprint(
    encoder_weights
)

save_checkpoint({
    "Encoder": encoder_weights,
    "Fingerprint": encoder_hash,
    "Architecture": MODEL_VERSION
}, OUT / "Pretrained_Structural_Encoder.pt")

del stage1
gc.collect()
torch.cuda.empty_cache()

seed_everything(SEED + 1)

stage2 = FairSTMoE()

stage2.structural.load_state_dict(
    encoder_weights,
    strict=True
)

print("\nPretrained ConvNeXt structural encoder transferred.")

stage2, results_stage2 = train_stage(
    model=stage2,
    stage=2,
    dataset="Dallas_Lifespan",
    epochs=EPOCHS_STAGE2,
    batch_size=BATCH_STAGE2,
    learning_rate=LR_STAGE2,
    transferred_fingerprint=encoder_hash
)

results_stage1.insert(
    0, "Stage", 1
)

results_stage2.insert(
    0, "Stage", 2
)

final = pd.concat(
    [results_stage1, results_stage2],
    ignore_index=True
)

save_csv(
    final,
    OUT / "Complete_Validation_Results.csv"
)

save_json({
    "Status": "Completed",
    "Architecture": MODEL_VERSION,
    "Stage_1_Completed": True,
    "Stage_2_Completed": True,
    "Participant_Leakage": 0,
    "Exact_Duplicate_Conflicts": 0,
    "Test_Images_Used": 0,
    "External_Images_Used": 0
}, OUT / "Complete_Training_Status.json")

print("\n" + "=" * 75)
print("FINAL FAIR-STMoE TRAINING AND VALIDATION RESULTS")
print("=" * 75)

display(final.round(4))

print("\nStage 1: COMPLETED")
print("Stage 2: COMPLETED")
print("Participant leakage checks: PASSED")
print("Multimodal pairing checks: PASSED")
print("Test images used: 0")
print("External images used: 0")
print("All models and results saved to:", OUT)
