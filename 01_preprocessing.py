import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", 'boto3', 'tqdm', 'xlrd', 'openpyxl', 'nibabel', 'scikit-learn', 'scipy', 'matplotlib'])

from google.colab import drive
from IPython.display import display
import importlib.util
if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "torch"])
drive.mount("/content/drive")

import os
import json
import tarfile
import subprocess
import boto3
import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm
from botocore import UNSIGNED
from botocore.config import Config
from boto3.s3.transfer import TransferConfig

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research/Datasets")
ROOT.mkdir(parents=True, exist_ok=True)

FULL_DOWNLOAD = False
EXTRACT_IXI = True
KEEP_IXI_ARCHIVE = False

DATASETS = {
    "Dallas_Lifespan": "ds004856",
    "PEARL_Neuro": "ds004796",
    "Parkinsons": "ds005892"
}

BUCKET = "openneuro.org"

s3 = boto3.client(
    "s3",
    config=Config(
        signature_version=UNSIGNED,
        connect_timeout=60,
        read_timeout=120,
        retries={"max_attempts": 10, "mode": "standard"}
    )
)

transfer_config = TransferConfig(
    max_concurrency=4,
    num_download_attempts=10
)

def download_http(url, destination):
    destination = Path(destination)

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {destination.name}")
        return

    partial = destination.with_name(destination.name + ".part")

    subprocess.run([
        "wget", "-c",
        "--tries=10",
        "--timeout=60",
        "--show-progress",
        "-O", str(partial), url
    ], check=True)

    partial.replace(destination)

def download_ixi():
    print("\n" + "=" * 65)
    print("STAGE 1: IXI DATASET")
    print("=" * 65)

    folder = ROOT / "IXI"
    folder.mkdir(exist_ok=True)

    base = (
        "https://biomedic.doc.ic.ac.uk/"
        "brain-development/downloads/IXI/"
    )

    archive = folder / "IXI-T1.tar"
    extracted = folder / "T1_MRI"
    marker = extracted / ".extraction_complete"

    download_http(base + "IXI.xls", folder / "IXI.xls")

    if not EXTRACT_IXI or not marker.exists():
        download_http(base + "IXI-T1.tar", archive)

    if EXTRACT_IXI and not marker.exists():
        extracted.mkdir(exist_ok=True)

        with tarfile.open(archive, "r:*") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]

            for member in tqdm(members, desc="Extracting IXI"):
                target = (extracted / member.name).resolve()

                if not target.is_relative_to(extracted.resolve()):
                    raise RuntimeError("Unsafe archive path detected.")

                tar.extract(member, path=extracted, filter="data")

        marker.touch()

        if not KEEP_IXI_ARCHIVE:
            archive.unlink()

    demographics = pd.read_excel(folder / "IXI.xls")
    demographics.to_csv(folder / "IXI_demographics.csv", index=False)

    print(f"T1 MRI files: {len(list(extracted.rglob('*.nii*')))}")
    print(f"Demographic rows: {len(demographics)}")
    print(f"Saved to: {folder}")

def select_file(relative_path):

    if FULL_DOWNLOAD:
        return True

    path = Path(relative_path)
    name = path.name.lower()

    if any(part.startswith(".") for part in path.parts):
        return False

    if name.endswith((
        ".tsv", ".tsv.gz", ".csv", ".xlsx", ".xls", ".pdf"
    )):
        return True

    if name.startswith(("readme", "license", "changes")):
        return True

    if name.endswith(".json"):
        return True

    if name.endswith((".nii", ".nii.gz")):

        if not path.parts[0].startswith("sub-"):
            return False

        is_t1 = "_t1w." in name
        is_rest = "_bold." in name and "rest" in name

        return is_t1 or is_rest

    return False

def download_openneuro(dataset_name, dataset_id):

    print("\n" + "=" * 65)
    print(f"DOWNLOADING: {dataset_name} ({dataset_id})")
    print("=" * 65)

    folder = ROOT / dataset_name
    folder.mkdir(exist_ok=True)

    prefix = dataset_id + "/"
    paginator = s3.get_paginator("list_objects_v2")
    files = []

    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):

        for obj in page.get("Contents", []):

            key = obj["Key"]
            relative = key[len(prefix):]

            if not relative or relative.endswith("/"):
                continue

            if select_file(relative):
                files.append({
                    "key": key,
                    "path": relative,
                    "size": obj["Size"]
                })

    if not files:
        raise RuntimeError(f"No matching files found for {dataset_id}")

    total_size = sum(f["size"] for f in files)

    print(f"Selected files: {len(files):,}")
    print(f"Download size: {total_size / 1024**3:.2f} GB")

    pd.DataFrame(files).to_csv(
        folder / "download_manifest.csv", index=False
    )

    failed = []

    with tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=dataset_name
    ) as progress:

        for item in files:

            destination = folder / item["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)

            if (
                destination.exists()
                and destination.stat().st_size == item["size"]
            ):
                progress.update(item["size"])
                continue

            partial = destination.with_name(
                destination.name + ".part"
            )

            try:
                s3.download_file(
                    BUCKET,
                    item["key"],
                    str(partial),
                    Config=transfer_config
                )

                if partial.stat().st_size != item["size"]:
                    raise IOError("Downloaded file size mismatch")

                partial.replace(destination)
                progress.update(item["size"])

            except Exception as error:
                failed.append({
                    "file": item["path"],
                    "error": str(error)
                })

    with open(folder / "failed_downloads.json", "w") as f:
        json.dump(failed, f, indent=2)

    t1_files = list(folder.rglob("*_T1w.nii*"))

    fmri_files = [
        p for p in folder.rglob("*_bold.nii*")
        if "rest" in p.name.lower()
    ]

    print(f"\nDataset: {dataset_name}")
    print(f"T1 MRI scans: {len(t1_files)}")
    print(f"Resting-state fMRI scans: {len(fmri_files)}")
    print(f"Failed downloads: {len(failed)}")
    print(f"Saved to: {folder}")

    if not fmri_files:
        print("WARNING: No resting-state fMRI files matched.")

    if failed:
        print("Rerun this cell to retry incomplete files.")

    return len(failed)

errors = {}

try:
    download_ixi()
except Exception as error:
    errors["IXI"] = str(error)

for name, dataset_id in DATASETS.items():
    try:
        failed_count = download_openneuro(name, dataset_id)
        if failed_count:
            errors[name] = f"{failed_count} incomplete files"
    except Exception as error:
        errors[name] = str(error)

summary = []

for folder in ROOT.iterdir():

    if not folder.is_dir():
        continue

    files = [
        p for p in folder.rglob("*")
        if p.is_file() and ".part" not in p.name
    ]

    nifti = [
        p for p in files
        if p.name.endswith((".nii", ".nii.gz"))
    ]

    subjects = {
        p.name.split("_")[0]
        for p in nifti
        if p.name.startswith("sub-")
    }

    summary.append({
        "Dataset": folder.name,
        "Total Files": len(files),
        "MRI Files": len(nifti),
        "BIDS Imaging Subjects": len(subjects) if subjects else None,
        "Storage (GB)": round(
            sum(p.stat().st_size for p in files) / 1024**3, 2
        ),
        "Status": errors.get(folder.name, "Completed")
    })

summary = pd.DataFrame(summary)
summary.to_csv(ROOT / "Dataset_Download_Summary.csv", index=False)

print("\n" + "=" * 65)
print("FINAL DATASET DOWNLOAD SUMMARY")
print("=" * 65)

display(summary)

if errors:
    print("Incomplete downloads:", errors)
else:
    print("All selected download operations completed.")

print(f"\nGoogle Drive location: {ROOT}")

if errors:
    raise RuntimeError(f"Incomplete dataset downloads: {errors}")
import subprocess, sys

import os
import re
import io
import json
import gzip
import errno
import shutil
import struct
import numpy as np
import pandas as pd
import nibabel as nib

from pathlib import Path
from tqdm.auto import tqdm
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
from IPython.display import display

drive.mount("/content/drive", force_remount=True)

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research/Datasets")
OUTPUT = ROOT.parent / "Dataset_Audit_Fast"
LOCAL = Path("/content/brain_age_audit_checkpoints")

OUTPUT.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)

WORKERS = 4
CHECKPOINT_EVERY = 25

VERIFY_ALL_FILE_SIZES = False

DATASETS = {
    "IXI": ROOT / "IXI",
    "Dallas_Lifespan": ROOT / "Dallas_Lifespan",
    "PEARL_Neuro": ROOT / "PEARL_Neuro",
    "Parkinsons": ROOT / "Parkinsons"
}

DISCONNECT_ERRORS = {
    errno.ENOTCONN,
    errno.EIO,
    errno.ESTALE,
    errno.ETIMEDOUT,
    errno.ENODEV
}

def check_drive():
    with os.scandir(ROOT) as entries:
        next(entries, None)

def normalize_id(value, dataset):

    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    if dataset == "IXI":
        match = re.fullmatch(
            r"(?:ixi[-_]?)?(\d+)(?:\.0)?", value
        )
        return f"ixi{int(match.group(1)):03d}" if match else None

    return re.sub(r"^sub-", "", value)

def get_subject(relative_path, dataset):

    path = Path(relative_path)

    if dataset == "IXI":
        match = re.search(r"IXI\d+", path.name, re.I)
        return normalize_id(match.group(), dataset) if match else None

    sid = next(
        (p for p in path.parts if p.startswith("sub-")),
        None
    )

    return normalize_id(sid, dataset)

def get_session(relative_path):

    return next(
        (p for p in Path(relative_path).parts if p.startswith("ses-")),
        "No_Session"
    )

def is_nifti(name):
    return name.lower().endswith((".nii", ".nii.gz"))

def get_modality(relative_path, dataset):

    name = Path(relative_path).name.lower()

    if dataset == "IXI" or "_t1w." in name:
        return "T1"

    if "_bold." in name and "rest" in name:
        return "Resting_fMRI"

    return "Other"

def save_report(df, filename):

    local_file = LOCAL / filename
    df.to_csv(local_file, index=False)

    temporary = OUTPUT / (filename + ".tmp")

    shutil.copyfile(local_file, temporary)
    os.replace(temporary, OUTPUT / filename)

def get_inventory(dataset, folder):

    manifest = folder / "download_manifest.csv"

    if manifest.is_file():

        df = pd.read_csv(manifest)

        inventory = [
            {
                "File": str(row.path),
                "Expected_Bytes": int(row.size)
            }
            for row in df.itertuples(index=False)
        ]

    else:

        inventory = [
            {
                "File": str(p.relative_to(folder)),
                "Expected_Bytes": None
            }
            for p in folder.rglob("*")
            if p.is_file()
        ]

    return inventory

def read_nifti_header(path):

    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(path, "rb") as f:
        raw = f.read(540)

    if len(raw) < 348:
        raise ValueError("Incomplete NIfTI header")

    little = struct.unpack("<i", raw[:4])[0]
    big = struct.unpack(">i", raw[:4])[0]

    if 348 in (little, big):

        header = nib.Nifti1Header(
            binaryblock=raw[:348],
            check=False
        )

    elif 540 in (little, big):

        if len(raw) < 540:
            raise ValueError("Incomplete NIfTI-2 header")

        header = nib.Nifti2Header(
            binaryblock=raw[:540],
            check=False
        )

    else:
        raise ValueError("Invalid NIfTI header signature")

    return header

def audit_scan(item, dataset, folder):

    relative = item["File"]
    path = folder / relative

    record = {
        "Dataset": dataset,
        "Participant_ID": get_subject(relative, dataset),
        "Session": get_session(relative),
        "Modality": get_modality(relative, dataset),
        "File": relative,
        "Expected_Bytes": item["Expected_Bytes"]
    }

    try:

        header = read_nifti_header(path)

        shape = tuple(int(x) for x in header.get_data_shape())
        zooms = tuple(float(x) for x in header.get_zooms())

        affine = header.get_best_affine()
        space_unit, time_unit = header.get_xyzt_units()

        if len(shape) not in (3, 4):
            raise ValueError(f"Unexpected dimensions: {shape}")

        if any(x <= 0 for x in shape):
            raise ValueError("Invalid dimensions")

        if any(not np.isfinite(x) or x <= 0 for x in zooms[:3]):
            raise ValueError("Invalid voxel spacing")

        if not np.isfinite(affine).all():
            raise ValueError("Invalid affine")

        if abs(np.linalg.det(affine[:3, :3])) < 1e-10:
            raise ValueError("Singular affine")

        if record["Modality"] == "T1" and len(shape) != 3:
            raise ValueError("T1 MRI is not three-dimensional")

        if record["Modality"] == "Resting_fMRI" and (
            len(shape) != 4 or shape[3] < 2
        ):
            raise ValueError("Invalid functional MRI dimensions")

        tr_factor = {
            "sec": 1,
            "msec": 0.001,
            "usec": 0.000001
        }

        tr = (
            zooms[3] * tr_factor[time_unit]
            if len(shape) == 4 and time_unit in tr_factor
            else None
        )

        record.update({
            "Shape": str(shape),
            "Dimensions": len(shape),
            "X": shape[0],
            "Y": shape[1],
            "Z": shape[2],
            "Timepoints": shape[3] if len(shape) == 4 else None,
            "Voxel_X": zooms[0],
            "Voxel_Y": zooms[1],
            "Voxel_Z": zooms[2],
            "Spatial_Unit": space_unit,
            "TR_Raw": zooms[3] if len(shape) == 4 else None,
            "TR_Unit": time_unit if len(shape) == 4 else None,
            "TR_Seconds": tr,
            "Orientation": "".join(
                a or "?" for a in nib.aff2axcodes(affine)
            ),
            "Data_Type": str(header.get_data_dtype()),
            "Qform_Code": int(header["qform_code"]),
            "Sform_Code": int(header["sform_code"]),
            "Status": "Header_OK",
            "Error": ""
        })

    except OSError as error:

        if error.errno in DISCONNECT_ERRORS:
            raise

        record["Status"] = "Read_Error"
        record["Error"] = str(error)

    except Exception as error:

        record["Status"] = "Invalid_Header"
        record["Error"] = str(error)

    return record

def run_scan_audit(dataset, folder, inventory):

    filename = f"{dataset}_Scan_Audit.csv"

    scan_items = [
        item for item in inventory
        if is_nifti(item["File"])
        and "derivatives" not in Path(item["File"]).parts
        and get_modality(item["File"], dataset) != "Other"
    ]

    previous = []

    for checkpoint in [OUTPUT / filename, LOCAL / filename]:

        if checkpoint.is_file():

            old = pd.read_csv(
                checkpoint,
                dtype={"Participant_ID": str, "File": str}
            )

            previous.extend(old.to_dict("records"))

    completed = {
        row["File"]: row for row in previous
        if row.get("Status") == "Header_OK"
    }

    current_files = {item["File"] for item in scan_items}

    completed = {
        key: value for key, value in completed.items()
        if key in current_files
    }

    pending = [
        item for item in scan_items
        if item["File"] not in completed
    ]

    print(f"MRI scans discovered: {len(scan_items):,}")
    print(f"Recovered completed scans: {len(completed):,}")
    print(f"Remaining scans: {len(pending):,}")

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:

        with tqdm(
            total=len(scan_items),
            initial=len(completed),
            desc=f"{dataset}: MRI headers"
        ) as progress:

            for start in range(0, len(pending), CHECKPOINT_EVERY):

                batch = pending[start:start + CHECKPOINT_EVERY]

                results = list(executor.map(
                    lambda item: audit_scan(item, dataset, folder),
                    batch
                ))

                for record in results:
                    completed[record["File"]] = record

                save_report(
                    pd.DataFrame(completed.values()),
                    filename
                )

                progress.update(len(batch))

    return pd.DataFrame(completed.values())

all_scans = []
for dataset, folder in DATASETS.items():
    inventory = get_inventory(dataset, folder)
    scan_frame = run_scan_audit(dataset, folder, inventory)
    if scan_frame.empty:
        raise RuntimeError(f"No MRI scans discovered for {dataset}")
    all_scans.append(scan_frame)
    save_report(pd.concat(all_scans, ignore_index=True), "02_Complete_MRI_Scan_Audit.csv")
import re
import pandas as pd
from pathlib import Path
from IPython.display import display

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
DATA = ROOT / "Datasets"
AUDIT = ROOT / "Dataset_Audit_Fast"

scans = pd.read_csv(
    AUDIT / "02_Complete_MRI_Scan_Audit.csv",
    dtype={"Participant_ID": str}
)

scans = scans[scans["Status"] == "Header_OK"].copy()

def normalize_id(x):
    return str(x).strip().lower().removeprefix("sub-")

scans["Participant_ID"] = scans["Participant_ID"].map(normalize_id)

ixi = pd.read_excel(DATA / "IXI/IXI.xls")

id_col = next(c for c in ixi.columns if "IXI" in c.upper())
sex_col = next(c for c in ixi.columns if "SEX" in c.upper())

ixi["Participant_ID"] = (
    pd.to_numeric(ixi[id_col], errors="coerce")
    .map(lambda x: f"ixi{int(x):03d}" if pd.notna(x) else None)
)

ixi["Age"] = pd.to_numeric(ixi["AGE"], errors="coerce")
ixi["Sex"] = pd.to_numeric(
    ixi[sex_col], errors="coerce"
).map({1: "Male", 2: "Female"})

ixi = ixi.merge(
    scans.loc[
        scans.Dataset == "IXI", ["Participant_ID"]
    ].drop_duplicates(),
    on="Participant_ID"
)

ixi_valid = ixi.dropna(subset=["Age", "Sex"])
ixi_valid = ixi_valid[ixi_valid.Age.between(18, 110)]

print("\n========== IXI ==========")
print("Eligible unique participants:",
      ixi_valid.Participant_ID.nunique())
print(ixi_valid.Sex.value_counts())
print(ixi_valid.Age.describe())

dallas = pd.read_csv(
    DATA / "Dallas_Lifespan/participants.tsv", sep="\t"
)

dallas["Participant_ID"] = dallas.participant_id.map(normalize_id)

ds = scans[scans.Dataset == "Dallas_Lifespan"].copy()

ds = ds.merge(
    dallas[[
        "Participant_ID", "Sex",
        "AgeMRI_W1", "AgeMRI_W2", "AgeMRI_W3"
    ]],
    on="Participant_ID", how="left", validate="many_to_one"
)

ds["Age"] = ds.apply(
    lambda r: r.get(
        "AgeMRI_W" + str(r.Session).lower().replace("ses-wave", ""),
        None
    ),
    axis=1
)

ds["Age"] = pd.to_numeric(ds.Age, errors="coerce")
ds["Sex"] = ds.Sex.str.lower().map({"m": "Male", "f": "Female"})

ds_valid = ds[
    ds.Age.between(18, 110) & ds.Sex.notna()
].copy()

pairs = (
    ds_valid.groupby(["Participant_ID", "Session"])
    .Modality.nunique()
    .reset_index(name="Modalities")
)

pairs = pairs[pairs.Modalities == 2]

paired_ids = set(pairs.Participant_ID)

print("\n========== DALLAS LIFESPAN ==========")
print("Eligible participants:", ds_valid.Participant_ID.nunique())
print("Eligible paired participants:", len(paired_ids))
print("Eligible paired sessions:", len(pairs))
print("Eligible MRI scans:", len(ds_valid))

display(
    ds_valid.drop_duplicates("Participant_ID").Sex.value_counts()
)

display(
    ds_valid.groupby("Session").agg(
        Participants=("Participant_ID", "nunique"),
        Scans=("File", "count"),
        Min_Age=("Age", "min"),
        Max_Age=("Age", "max")
    )
)

pearl = pd.read_csv(
    DATA / "PEARL_Neuro/participants.tsv", sep="\t"
)

pearl["Participant_ID"] = pearl.participant_id.map(normalize_id)

pearl = pearl.merge(
    scans.loc[
        scans.Dataset == "PEARL_Neuro", ["Participant_ID"]
    ].drop_duplicates(),
    on="Participant_ID"
)

def apoe_status(value):
    alleles = re.fullmatch(
        r"e([234])/e([234])",
        str(value).strip().lower().replace("ε", "e")
    )
    if not alleles:
        return None
    return int("4" in alleles.groups())

pearl["APOE4_Carrier"] = pearl.APOE_haplotype.map(apoe_status)

print("\n========== PEARL-NEURO ==========")
print("Imaging participants:", pearl.Participant_ID.nunique())
print("APOE haplotypes:")
print(pearl.APOE_haplotype.value_counts(dropna=False))
print("\nAPOE4 carrier status (0=Non-carrier, 1=Carrier):")
print(pearl.APOE4_Carrier.value_counts(dropna=False))
print("\nOriginal sex codes:")
print(pearl.sex.value_counts(dropna=False))
print("\nAge statistics:")
print(pd.to_numeric(pearl.age, errors="coerce").describe())

pd_data = pd.read_csv(
    DATA / "Parkinsons/participants.tsv", sep="\t"
)

pd_data["Participant_ID"] = pd_data.participant_id.map(normalize_id)

pd_data = pd_data.merge(
    scans.loc[
        scans.Dataset == "Parkinsons", ["Participant_ID"]
    ].drop_duplicates(),
    on="Participant_ID"
)

print("\n========== PARKINSON'S ==========")
print("Participants:", pd_data.Participant_ID.nunique())
display(pd.crosstab(pd_data.group, pd_data.sex, margins=True))
display(pd_data.groupby("group").age.describe())

OUT = ROOT / "Verified_Metadata"
OUT.mkdir(exist_ok=True)

ixi_valid.to_csv(OUT / "IXI_Eligible.csv", index=False)
ds_valid.to_csv(OUT / "Dallas_Eligible_Scans.csv", index=False)
pairs.to_csv(OUT / "Dallas_Paired_Sessions.csv", index=False)
pearl.to_csv(OUT / "PEARL_Imaging_Metadata.csv", index=False)
pd_data.to_csv(OUT / "Parkinsons_Imaging_Metadata.csv", index=False)

print("\nAll verified metadata saved to:", OUT)

import json
import pandas as pd
from pathlib import Path
from IPython.display import display

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
META = ROOT / "Verified_Metadata"
OUT = ROOT / "Cleaned_Metadata"
OUT.mkdir(parents=True, exist_ok=True)

ixi = pd.read_csv(
    META / "IXI_Eligible.csv",
    dtype={"Participant_ID": str}
)

print("=" * 65)
print("IXI METADATA CLEANING")
print("=" * 65)

print("Original rows:", len(ixi))
print("Unique participants:", ixi.Participant_ID.nunique())

duplicates = ixi[
    ixi.duplicated("Participant_ID", keep=False)
].sort_values("Participant_ID")

duplicates.to_csv(
    OUT / "IXI_Duplicate_Records.csv", index=False
)

conflicts = (
    ixi.groupby("Participant_ID")[["Age", "Sex"]]
    .nunique()
    .reset_index()
)

conflicts = conflicts[
    (conflicts["Age"] > 1) |
    (conflicts["Sex"] > 1)
]

conflict_ids = set(conflicts.Participant_ID)

conflict_records = ixi[
    ixi.Participant_ID.isin(conflict_ids)
]

conflict_records.to_csv(
    OUT / "IXI_Conflicting_Records.csv", index=False
)

ixi_clean = (
    ixi[~ixi.Participant_ID.isin(conflict_ids)]
    .drop_duplicates("Participant_ID")
    .copy()
)

assert ixi_clean.Participant_ID.is_unique

ixi_clean.to_csv(
    OUT / "IXI_Cleaned_Eligible.csv", index=False
)

print("\nParticipants with repeated metadata:",
      duplicates.Participant_ID.nunique())

print("Participants with conflicting demographics:",
      len(conflict_ids))

print("Final unambiguous participants:", len(ixi_clean))

print("\nCorrected sex distribution:")
display(ixi_clean.Sex.value_counts())

print("\nCorrected age statistics:")
display(ixi_clean.Age.describe())

if conflict_ids:
    print("\nCONFLICTING RECORDS:")
    display(conflict_records[
        ["Participant_ID", "Age", "Sex"]
    ])

dallas = pd.read_csv(
    META / "Dallas_Eligible_Scans.csv",
    dtype={"Participant_ID": str}
)

pairs = pd.read_csv(
    META / "Dallas_Paired_Sessions.csv",
    dtype={"Participant_ID": str}
)

print("\n" + "=" * 65)
print("DALLAS LIFESPAN")
print("=" * 65)

print("Unique participants:",
      dallas.Participant_ID.nunique())

print("Unique paired participants:",
      pairs.Participant_ID.nunique())

print("Paired sessions:", len(pairs))

print("Unpaired participants:",
      dallas.Participant_ID.nunique() -
      pairs.Participant_ID.nunique())

print("Total MRI scans:", len(dallas))

age_check = (
    dallas.groupby(["Participant_ID", "Session"])
    .Age.nunique()
)

print("Sessions with conflicting ages:",
      int((age_check > 1).sum()))

print("\n" + "=" * 65)
print("PEARL-NEURO")
print("=" * 65)

pearl = pd.read_csv(META / "PEARL_Imaging_Metadata.csv")

json_path = (
    ROOT / "Datasets/PEARL_Neuro/participants.json"
)

if json_path.exists():
    with open(json_path) as f:
        dictionary = json.load(f)

    for key, value in dictionary.items():
        if key.lower() in ["sex", "gender"]:
            print("Official sex encoding:")
            print(json.dumps(value, indent=2))
else:
    print("Metadata dictionary unavailable.")

print("\nSex vs APOE4 distribution:")

display(pd.crosstab(
    pearl.sex,
    pearl.APOE4_Carrier,
    margins=True
))

summary = pd.DataFrame([
    {
        "Dataset": "IXI",
        "Eligible_Participants": len(ixi_clean)
    },
    {
        "Dataset": "Dallas_Lifespan",
        "Eligible_Participants": dallas.Participant_ID.nunique()
    },
    {
        "Dataset": "PEARL_Neuro",
        "Eligible_Participants": pearl.Participant_ID.nunique()
    },
    {
        "Dataset": "Parkinsons",
        "Eligible_Participants": pd.read_csv(
            META / "Parkinsons_Imaging_Metadata.csv"
        ).Participant_ID.nunique()
    }
])

summary.to_csv(
    OUT / "Final_Eligible_Participants.csv", index=False
)

print("\nFINAL ELIGIBLE PARTICIPANTS")
display(summary)

import subprocess, sys

import os
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import nibabel as nib

from pathlib import Path
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from nibabel.orientations import (
    io_orientation, axcodes2ornt, ornt_transform,
    apply_orientation, inv_ornt_aff
)
from google.colab import drive
from IPython.display import display

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
DATA = ROOT / "Datasets"
AUDIT = ROOT / "Dataset_Audit_Fast"
META = ROOT / "Verified_Metadata"
CLEAN = ROOT / "Cleaned_Metadata"

OUT = ROOT / "Preprocessed_Training"
REPORTS = OUT / "Reports"
SPLITS = OUT / "Splits"
SCRATCH = Path("/content/mri_preprocessing_temp")

for folder in [OUT, REPORTS, SPLITS, SCRATCH]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
NORMALIZATION_PERCENTILE = 99

SAVE_EVERY = 20
PIPELINE_VERSION = "native_ras_scale_v1"

audit = pd.read_csv(
    AUDIT / "02_Complete_MRI_Scan_Audit.csv",
    dtype={"Participant_ID": str}
)

audit = audit[audit.Status == "Header_OK"].copy()

ixi_meta = pd.read_csv(
    CLEAN / "IXI_Cleaned_Eligible.csv",
    dtype={"Participant_ID": str}
)

ixi = audit[
    (audit.Dataset == "IXI") &
    (audit.Modality == "T1")
].merge(
    ixi_meta[["Participant_ID", "Age", "Sex"]],
    on="Participant_ID",
    how="inner",
    validate="many_to_one"
)

dallas = pd.read_csv(
    META / "Dallas_Eligible_Scans.csv",
    dtype={"Participant_ID": str}
)

dallas = dallas[
    dallas.Modality.isin(["T1", "Resting_fMRI"])
].copy()

columns = [
    "Dataset", "Participant_ID", "Session",
    "Modality", "File", "Age", "Sex"
]

manifest = pd.concat(
    [ixi[columns], dallas[columns]],
    ignore_index=True
)

manifest["Age"] = pd.to_numeric(
    manifest["Age"], errors="coerce"
)

assert manifest.Age.between(18, 110).all()
assert manifest.Sex.isin(["Male", "Female"]).all()
assert not manifest.duplicated(["Dataset", "File"]).any()

assert ixi.Participant_ID.nunique() == 561
assert dallas.Participant_ID.nunique() == 464

print("\n========== ELIGIBLE DATASETS ==========")

display(
    manifest.groupby("Dataset").agg(
        Participants=("Participant_ID", "nunique"),
        MRI_Scans=("File", "count")
    )
)

split_records = []

for dataset, group in manifest.groupby("Dataset"):

    sex_check = group.groupby("Participant_ID").Sex.nunique()
    assert sex_check.max() == 1

    participants = (
        group.groupby("Participant_ID")
        .agg(
            Sex=("Sex", "first"),
            Baseline_Age=("Age", "min")
        )
        .reset_index()
        .sort_values("Participant_ID")
    )

    n = len(participants)
    n_train = round(TRAIN_RATIO * n)
    n_val = round(VAL_RATIO * n)

    train, remaining = train_test_split(
        participants,
        train_size=n_train,
        random_state=SEED,
        stratify=participants.Sex
    )

    val, test = train_test_split(
        remaining,
        train_size=n_val,
        random_state=SEED,
        stratify=remaining.Sex
    )

    for split_name, subset in [
        ("Train", train),
        ("Validation", val),
        ("Test", test)
    ]:

        subset = subset.copy()
        subset["Dataset"] = dataset
        subset["Split"] = split_name

        split_records.append(subset)

participant_splits = pd.concat(
    split_records, ignore_index=True
)

assert not participant_splits.duplicated(
    ["Dataset", "Participant_ID"]
).any()

manifest = manifest.merge(
    participant_splits[
        ["Dataset", "Participant_ID", "Split"]
    ],
    on=["Dataset", "Participant_ID"],
    how="left",
    validate="many_to_one"
)

assert manifest.Split.notna().all()

leakage = (
    manifest.groupby(
        ["Dataset", "Participant_ID"]
    ).Split.nunique()
)

assert leakage.max() == 1, "Participant leakage detected."

manifest["Processed_File"] = manifest.apply(
    lambda r: str(
        Path(r.Dataset) / r.Split / r.File
    ),
    axis=1
)

participant_splits.to_csv(
    SPLITS / "Participant_Splits.csv", index=False
)

manifest.to_csv(
    SPLITS / "Planned_Scan_Manifest.csv", index=False
)

print("\n========== PARTICIPANT SPLITS ==========")

display(pd.crosstab(
    participant_splits.Dataset,
    participant_splits.Split,
    margins=True
))

print("\n========== SEX DISTRIBUTION ==========")

display(pd.crosstab(
    [
        participant_splits.Dataset,
        participant_splits.Split
    ],
    participant_splits.Sex,
    margins=True
))

print("\n========== MRI SCAN DISTRIBUTION ==========")

display(pd.crosstab(
    [manifest.Dataset, manifest.Split],
    manifest.Modality,
    margins=True
))

def atomic_copy(source, destination):

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = destination.with_name(
        destination.name + ".part"
    )

    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)

def atomic_json(record, destination):

    temporary = destination.with_name(
        destination.name + ".part"
    )

    with open(temporary, "w") as f:
        json.dump(record, f, indent=2, allow_nan=False)

    os.replace(temporary, destination)

def save_csv(df, destination):

    local_file = SCRATCH / destination.name
    df.to_csv(local_file, index=False)
    atomic_copy(local_file, destination)

def calculate_scale(raw, slope, intercept):

    if raw.ndim == 3:
        sample = raw[::4, ::4, ::4]

    elif raw.ndim == 4:
        sample = raw[::4, ::4, ::4, ::8]

    else:
        raise ValueError("Unsupported MRI dimensionality.")

    sample = (
        sample.astype(np.float64) * slope + intercept
    )

    sample = np.abs(sample)
    sample = sample[
        np.isfinite(sample) & (sample > 0)
    ]

    if sample.size == 0:
        raise ValueError("Empty or zero-intensity MRI.")

    scale = float(np.percentile(
        sample, NORMALIZATION_PERCENTILE
    ))

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid intensity scale.")

    return scale

def preprocess_scan(row):

    source = DATA / row["Dataset"] / row["File"]
    destination = OUT / row["Processed_File"]

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    qc_path = destination.with_name(
        destination.name + ".qc.json"
    )

    if destination.exists() and qc_path.exists():

        try:
            with open(qc_path) as f:
                previous = json.load(f)

            if (
                previous["Status"] == "Completed"
                and previous["Pipeline_Version"] == PIPELINE_VERSION
                and previous["Output_Bytes"] ==
                    destination.stat().st_size
                and previous["Source_Bytes"] ==
                    source.stat().st_size
            ):
                return previous

        except (KeyError, ValueError, OSError):
            pass

    with tempfile.TemporaryDirectory(
        dir=SCRATCH
    ) as temporary:

        temporary = Path(temporary)

        local_input = temporary / source.name
        local_output = temporary / "processed.nii.gz"

        shutil.copyfile(source, local_input)

        img = nib.load(str(local_input))

        original_shape = tuple(
            int(x) for x in img.shape
        )

        original_zooms = tuple(
            float(x) for x in img.header.get_zooms()
        )

        original_affine = img.affine.copy()
        original_orientation = "".join(
            nib.aff2axcodes(original_affine)
        )

        if row["Modality"] == "T1":
            assert len(original_shape) == 3

        elif row["Modality"] == "Resting_fMRI":
            assert len(original_shape) == 4

        if not np.isfinite(original_affine).all():
            raise ValueError("Invalid affine matrix.")

        if abs(np.linalg.det(
            original_affine[:3, :3]
        )) < 1e-10:
            raise ValueError("Singular affine matrix.")

        raw = np.asanyarray(
            img.dataobj.get_unscaled()
        )

        if not np.isfinite(raw).all():
            raise ValueError("Non-finite MRI voxels found.")

        slope = float(img.dataobj.slope)
        intercept = float(img.dataobj.inter)

        if (
            not np.isfinite(slope)
            or not np.isfinite(intercept)
            or slope == 0
        ):
            raise ValueError("Invalid original NIfTI scaling.")

        scale = calculate_scale(
            raw, slope, intercept
        )

        transform = ornt_transform(
            io_orientation(original_affine),
            axcodes2ornt(("R", "A", "S"))
        )

        voxel_transform = inv_ornt_aff(
            transform, original_shape[:3]
        )

        reoriented = apply_orientation(
            raw, transform
        )

        new_affine = (
            original_affine @ voxel_transform
        )

        header = img.header.copy()

        output_img = img.__class__(
            reoriented,
            new_affine,
            header=header
        )

        output_img.set_data_dtype(
            img.get_data_dtype()
        )

        qform, qcode = img.get_qform(coded=True)
        sform, scode = img.get_sform(coded=True)

        if qcode:
            output_img.set_qform(
                qform @ voxel_transform,
                code=int(qcode)
            )
        else:
            output_img.set_qform(None, code=0)

        if scode:
            output_img.set_sform(
                sform @ voxel_transform,
                code=int(scode)
            )
        else:
            output_img.set_sform(
                None, code=0
            )

        if not qcode and not scode:
            output_img.set_sform(
                new_affine, code=2
            )

        spatial_zooms = tuple(
            float(x) for x in
            nib.affines.voxel_sizes(new_affine)
        )

        output_img.header.set_zooms(
            spatial_zooms + original_zooms[3:]
        )

        output_img.header.set_dim_info(
            freq=None, phase=None, slice=None
        )
        output_img.header["slice_code"] = 0

        output_img.header.set_slope_inter(
            slope / scale,
            intercept / scale
        )

        nib.save(
            output_img, str(local_output)
        )

        processed = nib.load(str(local_output))

        new_shape = tuple(
            int(x) for x in processed.shape
        )

        new_zooms = tuple(
            float(x) for x in
            processed.header.get_zooms()
        )

        new_orientation = "".join(
            nib.aff2axcodes(processed.affine)
        )

        assert new_orientation == "RAS"

        assert np.prod(original_shape) == np.prod(new_shape)

        assert sorted(original_shape[:3]) == sorted(
            new_shape[:3]
        )

        assert np.allclose(
            sorted(original_zooms[:3]),
            sorted(new_zooms[:3]),
            atol=1e-3
        )

        assert np.allclose(
            processed.affine, new_affine,
            atol=1e-3, rtol=1e-5
        )

        if len(original_shape) == 4:

            assert new_shape[3] == original_shape[3]

            assert np.isclose(
                original_zooms[3],
                new_zooms[3]
            )

            expected = (
                reoriented[..., 0].astype(np.float64)
                * slope + intercept
            ) / scale

            observed = np.asarray(
                processed.dataobj[..., 0]
            )

        else:

            expected = (
                reoriented.astype(np.float64)
                * slope + intercept
            ) / scale

            observed = processed.get_fdata(
                dtype=np.float64
            )

        assert np.allclose(
            observed, expected,
            rtol=1e-5, atol=1e-6
        ), "Intensity preservation check failed."

        source_bytes = int(local_input.stat().st_size)
        output_bytes = int(local_output.stat().st_size)

        atomic_copy(local_output, destination)

        if destination.stat().st_size != output_bytes:
            raise IOError("Output file size mismatch.")

        record = {
            "Pipeline_Version": PIPELINE_VERSION,
            "Dataset": row["Dataset"],
            "Participant_ID": row["Participant_ID"],
            "Session": row["Session"],
            "Split": row["Split"],
            "Modality": row["Modality"],
            "Age": float(row["Age"]),
            "Sex": row["Sex"],
            "Original_File": row["File"],
            "Processed_File": row["Processed_File"],
            "Original_Shape": list(original_shape),
            "Processed_Shape": list(new_shape),
            "Original_Orientation": original_orientation,
            "Processed_Orientation": new_orientation,
            "Original_Voxel_Spacing": list(original_zooms[:3]),
            "Processed_Voxel_Spacing": list(new_zooms[:3]),
            "Original_Affine": original_affine.tolist(),
            "Processed_Affine": processed.affine.tolist(),
            "Original_Slope": slope,
            "Original_Intercept": intercept,
            "Normalization_Scale": scale,
            "Stored_Data_Type": str(processed.get_data_dtype()),
            "Timepoints": (
                original_shape[3]
                if len(original_shape) == 4 else None
            ),
            "TR_Raw": (
                original_zooms[3]
                if len(original_shape) == 4 else None
            ),
            "Temporal_Unit": img.header.get_xyzt_units()[1],
            "Spatial_Interpolation": False,
            "Temporal_Downsampling": False,
            "Source_Bytes": source_bytes,
            "Output_Bytes": output_bytes,
            "Status": "Completed"
        }

        atomic_json(record, qc_path)

        return record

results = []
failures = []
connection_interrupted = False

for dataset in ["IXI", "Dallas_Lifespan"]:

    print("\n" + "=" * 70)
    print(f"PREPROCESSING: {dataset}")
    print("=" * 70)

    subset = manifest[
        manifest.Dataset == dataset
    ].copy()

    records = subset.to_dict("records")

    progress = tqdm(
        records,
        desc=f"{dataset}: preprocessing"
    )

    for index, row in enumerate(progress, start=1):

        try:

            result = preprocess_scan(row)
            results.append(result)

        except OSError as error:

            if error.errno in {5, 19, 107, 110, 116}:
                print("\nStorage connection interrupted.")
                print("Rerun the cell to resume.")
                connection_interrupted = True
                break

            failures.append({
                **row,
                "Error": str(error)
            })

        except Exception as error:

            failures.append({
                **row,
                "Error": str(error)
            })

        progress.set_postfix(
            Completed=len(results),
            Failed=len(failures)
        )

        if index % SAVE_EVERY == 0:

            pd.DataFrame(results).to_csv(
                SCRATCH / "Current_Preprocessing_Results.csv",
                index=False
            )

            pd.DataFrame(
                failures, columns=list(manifest.columns) + ["Error"]
            ).to_csv(
                SCRATCH / "Current_Preprocessing_Failures.csv",
                index=False
            )

    if connection_interrupted:
        break

    dataset_results = pd.DataFrame([
        r for r in results
        if r["Dataset"] == dataset
    ])

    save_csv(
        dataset_results,
        REPORTS / f"{dataset}_Preprocessing_Report.csv"
    )

    print(f"\nCompleted scans: {len(dataset_results):,}")
    print(f"Expected scans: {len(subset):,}")

results_df = pd.DataFrame(results)

failures_df = pd.DataFrame(
    failures,
    columns=list(manifest.columns) + ["Error"]
)

if not results_df.empty:

    results_df.to_csv(
        SCRATCH / "Complete_Preprocessing_Report.csv",
        index=False
    )

    processed_manifest = manifest.merge(
        results_df[[
            "Dataset", "Processed_File",
            "Processed_Shape", "Normalization_Scale",
            "Output_Bytes", "Status"
        ]],
        on=["Dataset", "Processed_File"],
        how="inner",
        validate="one_to_one"
    )

    assert (
        processed_manifest.groupby(
            ["Dataset", "Participant_ID"]
        ).Split.nunique().max() == 1
    )

    if not connection_interrupted:

        save_csv(
            results_df,
            REPORTS / "Complete_Preprocessing_Report.csv"
        )

        save_csv(
            processed_manifest,
            SPLITS / "Processed_Scan_Manifest.csv"
        )

        for split in ["Train", "Validation", "Test"]:

            split_manifest = processed_manifest[
                processed_manifest.Split == split
            ]

            save_csv(
                split_manifest,
                SPLITS / f"{split}_Manifest.csv"
            )

        save_csv(
            failures_df,
            REPORTS / "Failed_Scans.csv"
        )

    summary = (
        processed_manifest.groupby(
            ["Dataset", "Split"]
        )
        .agg(
            Participants=("Participant_ID", "nunique"),
            MRI_Scans=("Processed_File", "count"),
            Storage_Bytes=("Output_Bytes", "sum")
        )
        .reset_index()
    )

    summary["Storage_GB"] = (
        summary.Storage_Bytes / 1024**3
    ).round(3)

    print("\n========== PREPROCESSING SUMMARY ==========")

    display(summary.drop(columns="Storage_Bytes"))

    if not connection_interrupted:

        save_csv(
            summary,
            REPORTS / "Preprocessing_Summary.csv"
        )

print("\n" + "=" * 70)
print("FINAL PREPROCESSING STATUS")
print("=" * 70)

print(f"Expected MRI scans: {len(manifest):,}")
print(f"Successfully processed: {len(results):,}")
print(f"Failed scans: {len(failures):,}")

if (
    not connection_interrupted
    and len(results) == len(manifest)
    and not failures
):
    print("ALL TRAINING-DEVELOPMENT DATASETS COMPLETED.")
else:
    print("Preprocessing incomplete. Review errors and rerun.")

if connection_interrupted or failures or len(results) != len(manifest):
    raise RuntimeError("Source preprocessing is incomplete.")
import subprocess, sys

import os
import json
import shutil
import hashlib
import tempfile
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F

from pathlib import Path
from tqdm.auto import tqdm
from google.colab import drive
from IPython.display import display

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
PRE = ROOT / "Preprocessed_Training"
OUT = ROOT / "Model_Training"
CACHE = OUT / "Input_Cache"
LOCAL = Path("/content/Brain_Age_Cache")

for folder in [OUT, CACHE, LOCAL]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
T1_SIZE = 96
FMRI_SIZE = 32
TIMEPOINTS = 128
DISCARD_VOLUMES = 5
EXPECTED_TR = 2.0

CACHE_VERSION = "physical_fov_pool_v1"

torch.set_num_threads(2)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Runtime: CPU")
print("GPU required: No")
print("Model training: Disabled")

manifest = pd.read_csv(
    PRE / "Splits/Processed_Scan_Manifest.csv",
    dtype={"Participant_ID": str}
)

splits = pd.read_csv(
    PRE / "Splits/Participant_Splits.csv",
    dtype={"Participant_ID": str}
)

manifest = manifest[
    manifest.Status == "Completed"
].copy()

assert len(manifest) == 3073
assert set(manifest.Dataset) == {
    "IXI", "Dallas_Lifespan"
}

assert manifest.Age.between(18, 110).all()
assert manifest.Sex.isin(["Male", "Female"]).all()
assert manifest.Split.isin(
    ["Train", "Validation", "Test"]
).all()

assert not splits.duplicated(
    ["Dataset", "Participant_ID"]
).any()

assert not manifest.duplicated(
    ["Dataset", "File"]
).any()

assert manifest.Processed_File.is_unique

print("\n========== PARTICIPANT LEAKAGE AUDIT ==========")

leakage_records = []

for dataset, group in manifest.groupby("Dataset"):

    train_ids = set(
        group.loc[group.Split == "Train", "Participant_ID"]
    )

    val_ids = set(
        group.loc[group.Split == "Validation", "Participant_ID"]
    )

    test_ids = set(
        group.loc[group.Split == "Test", "Participant_ID"]
    )

    intersections = {
        "Train_Validation": len(train_ids & val_ids),
        "Train_Test": len(train_ids & test_ids),
        "Validation_Test": len(val_ids & test_ids)
    }

    assert all(v == 0 for v in intersections.values()), (
        f"Participant leakage detected in {dataset}"
    )

    assert group.groupby(
        "Participant_ID"
    ).Sex.nunique().max() == 1

    assert group.groupby([
        "Participant_ID", "Session"
    ]).Age.nunique().max() == 1

    leakage_records.append({
        "Dataset": dataset,
        "Train_Participants": len(train_ids),
        "Validation_Participants": len(val_ids),
        "Test_Participants": len(test_ids),
        **intersections,
        "Status": "Passed"
    })

check = manifest.merge(
    splits[["Dataset", "Participant_ID", "Split"]],
    on=["Dataset", "Participant_ID"],
    how="left",
    suffixes=("", "_Official"),
    validate="many_to_one"
)

assert check.Split_Official.notna().all()
assert (check.Split == check.Split_Official).all()

leakage_report = pd.DataFrame(leakage_records)

leakage_report.to_csv(
    OUT / "Participant_Leakage_Audit.csv",
    index=False
)

display(leakage_report)

development = manifest[
    manifest.Split.isin(["Train", "Validation"])
].copy()

assert len(development) == 2624

selected = (
    development.sort_values("File")
    .drop_duplicates([
        "Dataset",
        "Participant_ID",
        "Session",
        "Modality"
    ])
    .reset_index(drop=True)
)

assert not selected.duplicated([
    "Dataset", "Participant_ID", "Session", "Modality"
]).any()

assert not selected.Split.eq("Test").any()

selected.to_csv(
    OUT / "Selected_Development_Scans.csv",
    index=False
)

print("\n========== SELECTED MRI SCANS ==========")

display(pd.crosstab(
    [selected.Dataset, selected.Split],
    selected.Modality,
    margins=True
))

config = {
    "Seed": SEED,
    "T1_Size": T1_SIZE,
    "fMRI_Size": FMRI_SIZE,
    "Timepoints": TIMEPOINTS,
    "Discard_Volumes": DISCARD_VOLUMES,
    "Expected_TR": EXPECTED_TR,
    "Storage_Dtype": "float16",
    "Cache_Version": CACHE_VERSION,
    "Datasets": ["IXI", "Dallas_Lifespan"],
    "Included_Splits": ["Train", "Validation"],
    "Training_Performed": False
}

with open(OUT / "Input_Configuration.json", "w") as f:
    json.dump(config, f, indent=2)

def atomic_copy(source, destination):

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_name(
        destination.name + ".part"
    )

    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)

def atomic_json(record, destination):

    temporary = destination.with_name(
        destination.name + ".part"
    )

    with open(temporary, "w") as f:
        json.dump(record, f, indent=2)

    os.replace(temporary, destination)

def atomic_csv(frame, destination):

    temporary = destination.with_name(
        destination.name + ".part"
    )

    frame.to_csv(temporary, index=False)
    os.replace(temporary, destination)

def spatial_pool(tensor, spacing, target):

    shape = np.array(tensor.shape[-3:])
    extent = shape * np.asarray(spacing)

    new_shape = np.maximum(
        1,
        np.round(target * extent / extent.max())
    ).astype(int)

    new_shape = np.minimum(new_shape, target)

    tensor = F.adaptive_avg_pool3d(
        tensor,
        tuple(new_shape.tolist())
    )

    padding = []

    for size in new_shape[::-1]:

        difference = target - int(size)

        padding.extend([
            difference // 2,
            difference - difference // 2
        ])

    return F.pad(tensor, padding, value=0)

def expected_shape(modality):

    if modality == "T1":
        return (1, T1_SIZE, T1_SIZE, T1_SIZE)

    if modality == "Resting_fMRI":
        return (
            TIMEPOINTS, 1,
            FMRI_SIZE, FMRI_SIZE, FMRI_SIZE
        )

    raise ValueError(f"Unknown modality: {modality}")

@torch.inference_mode()
def create_input(source, modality):

    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:

        local_source = Path(tmp) / source.name

        shutil.copyfile(source, local_source)

        img = nib.load(str(local_source))

        assert nib.aff2axcodes(img.affine) == (
            "R", "A", "S"
        )

        spacing = nib.affines.voxel_sizes(img.affine)

        if modality == "T1":

            assert len(img.shape) == 3

            volume = img.get_fdata(dtype=np.float32)

            assert np.isfinite(volume).all()
            assert np.max(np.abs(volume)) > 0

            tensor = torch.from_numpy(
                np.ascontiguousarray(volume)
            )[None, None]

            tensor = spatial_pool(
                tensor, spacing, T1_SIZE
            )[0]

        elif modality == "Resting_fMRI":

            assert len(img.shape) == 4

            tr = float(img.header.get_zooms()[3])
            unit = img.header.get_xyzt_units()[1]

            conversion = {
                "sec": 1.0,
                "msec": 0.001,
                "usec": 0.000001
            }

            assert unit in conversion

            tr *= conversion[unit]

            assert np.isclose(
                tr, EXPECTED_TR, atol=1e-3
            ), f"Unexpected TR: {tr}"

            start = DISCARD_VOLUMES
            end = start + TIMEPOINTS

            assert img.shape[3] >= end

            volume = np.asarray(
                img.dataobj[..., start:end],
                dtype=np.float32
            )

            assert np.isfinite(volume).all()

            volume = np.ascontiguousarray(
                np.moveaxis(volume, -1, 0)
            )

            tensor = torch.from_numpy(
                volume
            )[:, None]

            tensor = spatial_pool(
                tensor, spacing, FMRI_SIZE
            )

            tensor = tensor - tensor.mean(
                dim=0, keepdim=True
            )

            rms = tensor.square().mean().sqrt()

            assert torch.isfinite(rms)
            assert rms > 0

            tensor = tensor / rms

        else:

            raise ValueError(f"Unknown modality: {modality}")

        assert torch.isfinite(tensor).all()

        array = tensor.numpy().astype(np.float16)

        assert array.shape == expected_shape(modality)
        assert np.isfinite(array).all()
        assert np.max(np.abs(array)) > 0

        return array

def prepare_cache(row):

    source = PRE / row.Processed_File

    key_text = (
        f"{CACHE_VERSION}|{row.Dataset}|"
        f"{row.Processed_File}|{row.Output_Bytes}|"
        f"{T1_SIZE}|{FMRI_SIZE}|{TIMEPOINTS}|"
        f"{DISCARD_VOLUMES}|{EXPECTED_TR}"
    )

    key = hashlib.sha256(
        key_text.encode()
    ).hexdigest()[:32]

    remote = CACHE / f"{key}.npy"
    qc_path = CACHE / f"{key}.json"

    if remote.exists() and qc_path.exists():

        try:

            with open(qc_path) as f:
                previous = json.load(f)

            if (
                previous["Cache_Version"] == CACHE_VERSION
                and previous["Cache_Key"] == key
                and previous["Output_Bytes"] ==
                    remote.stat().st_size
                and previous["Shape"] ==
                    list(expected_shape(row.Modality))
            ):

                return previous

        except (ValueError, KeyError):
            pass

    array = create_input(
        source, row.Modality
    )

    fingerprint = hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()

    local = LOCAL / f"{key}.npy"

    np.save(
        local, array, allow_pickle=False
    )

    atomic_copy(local, remote)

    assert remote.stat().st_size == local.stat().st_size

    record = {
        "Cache_Version": CACHE_VERSION,
        "Cache_Key": key,
        "Dataset": row.Dataset,
        "Participant_ID": row.Participant_ID,
        "Session": row.Session,
        "Modality": row.Modality,
        "Split": row.Split,
        "Age": float(row.Age),
        "Sex": row.Sex,
        "Processed_File": row.Processed_File,
        "Drive_Input": str(remote),
        "Fingerprint": fingerprint,
        "Shape": list(array.shape),
        "Data_Type": str(array.dtype),
        "Output_Bytes": int(remote.stat().st_size),
        "Status": "Completed"
    }

    atomic_json(record, qc_path)

    local.unlink(missing_ok=True)

    return record

print("\n========== CPU MODEL-INPUT PREPARATION ==========")

records = []

progress = tqdm(
    selected.itertuples(index=False),
    total=len(selected),
    desc="Preparing MRI inputs"
)

for index, row in enumerate(progress, start=1):

    try:

        result = prepare_cache(row)
        records.append(result)

    except Exception as error:

        failure = {
            "Dataset": row.Dataset,
            "Participant_ID": row.Participant_ID,
            "Session": row.Session,
            "Modality": row.Modality,
            "File": row.Processed_File,
            "Error": str(error)
        }

        pd.DataFrame([failure]).to_csv(
            LOCAL / "Preparation_Error.csv",
            index=False
        )

        print("\nPreparation interrupted:")
        print(failure)
        print("Completed input files remain saved in Drive.")
        print("Rerun this cell to resume.")

        raise

    progress.set_postfix(
        Dataset=row.Dataset,
        Modality=row.Modality,
        Completed=len(records)
    )

    if index % 25 == 0:

        atomic_csv(
            pd.DataFrame(records),
            OUT / "Preparation_Checkpoint.csv"
        )

cached = pd.DataFrame(records)

assert len(cached) == len(selected)
assert cached.Status.eq("Completed").all()

atomic_csv(
    cached,
    OUT / "Development_Input_Manifest.csv"
)

print("\n========== EXACT INPUT DUPLICATE AUDIT ==========")

cached["Global_ID"] = (
    cached.Dataset + "::" + cached.Participant_ID
)

duplicates = (
    cached.groupby(["Modality", "Fingerprint"])
    .agg(
        Participants=("Global_ID", "nunique"),
        Splits=("Split", "nunique")
    )
    .reset_index()
)

suspect = duplicates[
    (duplicates.Participants > 1) |
    (duplicates.Splits > 1)
]

suspect.to_csv(
    OUT / "Duplicate_Input_Audit.csv",
    index=False
)

if not suspect.empty:

    details = cached.merge(
        suspect[["Modality", "Fingerprint"]],
        on=["Modality", "Fingerprint"]
    )

    details.to_csv(
        OUT / "Potential_Duplicate_Inputs.csv",
        index=False
    )

    raise RuntimeError(
        "Potential duplicate MRI inputs detected. "
        "Resolve these before training."
    )

print("Exact development-input duplicate audit: PASSED")

session_records = []

for keys, group in cached.groupby([
    "Dataset",
    "Participant_ID",
    "Session",
    "Split"
]):

    dataset, sid, session, split = keys

    assert group.Age.nunique() == 1
    assert group.Sex.nunique() == 1
    assert group.Modality.is_unique

    paths = dict(zip(
        group.Modality, group.Drive_Input
    ))

    session_records.append({
        "Dataset": dataset,
        "Participant_ID": sid,
        "Session": session,
        "Split": split,
        "Age": float(group.Age.iloc[0]),
        "Sex": group.Sex.iloc[0],
        "T1": paths.get("T1", ""),
        "fMRI": paths.get("Resting_fMRI", ""),
        "Drive_T1": paths.get("T1", ""),
        "Drive_fMRI": paths.get("Resting_fMRI", ""),
        "Has_T1": "T1" in paths,
        "Has_fMRI": "Resting_fMRI" in paths,
        "Paired": (
            "T1" in paths and "Resting_fMRI" in paths
        )
    })

sessions = pd.DataFrame(session_records)

assert sessions.groupby([
    "Dataset", "Participant_ID"
]).Split.nunique().max() == 1

assert not sessions.Split.eq("Test").any()

atomic_csv(
    sessions,
    OUT / "Development_Session_Manifest.csv"
)

stage_configurations = []

for stage, dataset in [
    (1, "IXI"),
    (2, "Dallas_Lifespan")
]:

    folder = OUT / f"Stage_{stage}_Prepared_Data"
    folder.mkdir(exist_ok=True)

    train = sessions[
        (sessions.Dataset == dataset) &
        (sessions.Split == "Train")
    ].copy()

    val = sessions[
        (sessions.Dataset == dataset) &
        (sessions.Split == "Validation")
    ].copy()

    assert len(train) > 0
    assert len(val) > 0

    assert not (
        set(train.Participant_ID) &
        set(val.Participant_ID)
    )

    atomic_csv(train, folder / "Train_Manifest.csv")
    atomic_csv(val, folder / "Validation_Manifest.csv")

    participant_age = train.groupby(
        "Participant_ID"
    ).Age.mean()

    age_mean = float(participant_age.mean())
    age_std = float(participant_age.std(ddof=0))

    assert age_std > 0

    stage_configuration = {
        "Stage": stage,
        "Dataset": dataset,
        "Training_Participants": train.Participant_ID.nunique(),
        "Validation_Participants": val.Participant_ID.nunique(),
        "Training_Sessions": len(train),
        "Validation_Sessions": len(val),
        "Training_Paired_Sessions": int(train.Paired.sum()),
        "Validation_Paired_Sessions": int(val.Paired.sum()),
        "Training_Age_Mean": age_mean,
        "Training_Age_STD": age_std,
        "Training_Performed": False
    }

    atomic_json(
        stage_configuration,
        folder / "Training_Data_Configuration.json"
    )

    stage_configurations.append(stage_configuration)

    print(f"\n========== STAGE {stage}: {dataset} ==========")

    display(pd.DataFrame([stage_configuration]).T)

    print("\nParticipant-level sex distribution:")

    display(pd.crosstab(
        pd.concat([train, val])
        .drop_duplicates("Participant_ID").Split,
        pd.concat([train, val])
        .drop_duplicates("Participant_ID").Sex
    ))

summary = (
    sessions.groupby(["Dataset", "Split"])
    .agg(
        Participants=("Participant_ID", "nunique"),
        Sessions=("Session", "count"),
        T1_Samples=("Has_T1", "sum"),
        fMRI_Samples=("Has_fMRI", "sum"),
        Paired_Samples=("Paired", "sum")
    )
    .reset_index()
)

storage = (
    cached.groupby(["Dataset", "Split"])
    .Output_Bytes.sum()
    .reset_index()
)

storage["Storage_GB"] = (
    storage.Output_Bytes / 1024**3
).round(3)

summary = summary.merge(
    storage[["Dataset", "Split", "Storage_GB"]],
    on=["Dataset", "Split"]
)

atomic_csv(
    summary,
    OUT / "Prepared_Data_Summary.csv"
)

atomic_csv(
    pd.DataFrame(stage_configurations),
    OUT / "Training_Stages_Summary.csv"
)

print("\n" + "=" * 70)
print("FINAL CPU PREPARATION SUMMARY")
print("=" * 70)

display(summary)

print(
    "\nTotal prepared participants:",
    sessions[["Dataset", "Participant_ID"]]
    .drop_duplicates().shape[0]
)

print("Total prepared MRI inputs:", len(cached))
print("Total session-level samples:", len(sessions))

print(
    "Total cache storage:",
    round(cached.Output_Bytes.sum() / 1024**3, 3),
    "GB"
)

print("\nParticipant leakage: PASSED")
print("Exact input duplicate audit: PASSED")
print("Test images processed: 0")
print("External images processed: 0")
print("Model training performed: No")

atomic_json({
    "Status": "Completed",
    "Prepared_Inputs": len(cached),
    "Prepared_Sessions": len(sessions),
    "Participant_Leakage_Audit": "Passed",
    "Exact_Input_Duplicate_Audit": "Passed",
    "Training_Performed": False
}, OUT / "CPU_Preparation_Complete.json")

print("\nALL MODEL INPUTS SAVED TO GOOGLE DRIVE")
print("Output location:", OUT)
print("READY FOR GPU TRAINING")

import re, gzip
from fractions import Fraction
from scipy.signal import resample_poly
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform, apply_orientation
ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
OUT = ROOT / "External_Evaluation/Selective_TTA_Inputs"
CACHE = OUT / "External_Input_Cache"
LOCAL = Path("/content/External_TTA_Temp")
for folder in [OUT, CACHE, LOCAL]:
    folder.mkdir(parents=True, exist_ok=True)
T1_SIZE, FMRI_SIZE, TIMEPOINTS = 96, 32, 128
TARGET_TR, DISCARD_VOLUMES = 2.0, 5
DEVICE = torch.device("cpu")
def save_csv(frame, path):
    temp = path.with_name(path.name + ".part")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)

def save_json(record, path):
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(record, indent=2))
    os.replace(temp, path)

audit = pd.read_csv(
    ROOT / "Dataset_Audit_Fast/02_Complete_MRI_Scan_Audit.csv",
    dtype={"Participant_ID": str},
    keep_default_na=False
)

audit = audit[
    audit.Dataset.isin(["PEARL_Neuro", "Parkinsons"]) &
    audit.Status.eq("Header_OK")
].copy()

def normalize_id(value):
    return str(value).strip().lower().removeprefix("sub-")

audit["Participant_ID"] = (
    audit.Participant_ID.map(normalize_id)
)

assert audit.loc[
    audit.Dataset == "PEARL_Neuro",
    "Participant_ID"
].nunique() == 69

assert audit.loc[
    audit.Dataset == "Parkinsons",
    "Participant_ID"
].nunique() == 55

external = []

for (dataset, sid), group in audit.groupby(
    ["Dataset", "Participant_ID"]
):

    group = group.sort_values("File")

    t1 = group[group.Modality == "T1"]
    fmri = group[group.Modality == "Resting_fMRI"]

    assert len(fmri) > 0

    frow = fmri.iloc[0]

    if dataset == "Parkinsons":

        t1 = t1[t1.Session == frow.Session]

        assert len(t1) > 0

    external.append({
        "Dataset": dataset,
        "Participant_ID": sid,
        "T1_File": str(t1.iloc[0].File) if len(t1) else "",
        "fMRI_File": str(frow.File),
        "Session": str(frow.Session)
    })

external = pd.DataFrame(external)

assert len(external) == 124

save_csv(
    external,
    OUT / "External_Imaging_Manifest.csv"
)

print("\n========== EXTERNAL COHORTS ==========")
display(external.groupby("Dataset").size())

def spatial_pool(tensor, spacing, target):

    shape = np.array(tensor.shape[-3:])
    extent = shape * np.asarray(spacing)

    size = np.maximum(
        1,
        np.round(target * extent / extent.max())
    ).astype(int)

    size = np.minimum(size, target)

    tensor = F.adaptive_avg_pool3d(
        tensor, tuple(size.tolist())
    )

    padding = []

    for dimension in size[::-1]:

        difference = target - int(dimension)

        padding.extend([
            difference // 2,
            difference - difference // 2
        ])

    return F.pad(tensor, padding, value=0)

def local_nifti(source, directory):

    destination = Path(directory) / "scan.nii"

    if source.name.endswith(".gz"):

        with gzip.open(source, "rb") as src:
            with open(destination, "wb") as dst:
                shutil.copyfileobj(src, dst)

    else:
        shutil.copyfile(source, destination)

    return nib.load(str(destination), mmap=True)

@torch.no_grad()
def prepare_t1(source):

    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:

        img = local_nifti(source, tmp)

        assert len(img.shape) == 3

        volume = img.get_fdata(dtype=np.float32)

        assert np.isfinite(volume).all()

        sample = np.abs(volume[::4, ::4, ::4])
        sample = sample[sample > 0]

        assert len(sample) > 0

        scale = np.percentile(sample, 99)

        assert scale > 0

        transform = ornt_transform(
            io_orientation(img.affine),
            axcodes2ornt(("R", "A", "S"))
        )

        canonical = nib.as_closest_canonical(img)
        spacing = nib.affines.voxel_sizes(canonical.affine)

        volume = apply_orientation(
            volume / scale, transform
        )

        tensor = torch.from_numpy(
            np.ascontiguousarray(volume)
        )[None, None]

        tensor = spatial_pool(
            tensor, spacing, T1_SIZE
        )[0]

        return tensor.numpy().astype(np.float16)

@torch.no_grad()
def prepare_fmri(source):

    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:

        img = local_nifti(source, tmp)

        assert len(img.shape) == 4

        tr = float(img.header.get_zooms()[3])
        unit = img.header.get_xyzt_units()[1]

        conversions = {
            "sec": 1.0,
            "msec": 0.001,
            "usec": 0.000001
        }

        assert unit in conversions, "Unknown temporal unit."

        tr *= conversions[unit]

        transform = ornt_transform(
            io_orientation(img.affine),
            axcodes2ornt(("R", "A", "S"))
        )

        permutation = np.argsort(
            transform[:, 0].astype(int)
        )

        spacing = nib.affines.voxel_sizes(
            img.affine
        )[permutation]

        pooled = []

        for start in range(0, img.shape[3], 16):

            end = min(start + 16, img.shape[3])

            block = np.asarray(
                img.dataobj[..., start:end],
                dtype=np.float32
            )

            assert np.isfinite(block).all()

            block = apply_orientation(
                block, transform
            )

            block = np.ascontiguousarray(
                np.moveaxis(block, -1, 0)
            )

            tensor = torch.from_numpy(block)[:, None]

            pooled.append(
                spatial_pool(
                    tensor, spacing, FMRI_SIZE
                ).numpy()
            )

        sequence = np.concatenate(pooled, axis=0)

        if not np.isclose(tr, TARGET_TR):

            ratio = Fraction(
                float(tr / TARGET_TR)
            ).limit_denominator(100)

            sequence = resample_poly(
                sequence,
                up=ratio.numerator,
                down=ratio.denominator,
                axis=0,
                padtype="line"
            )

        start = DISCARD_VOLUMES
        end = start + TIMEPOINTS

        assert len(sequence) >= end

        sequence = sequence[start:end].astype(np.float32)

        sequence -= sequence.mean(
            axis=0, keepdims=True
        )

        rms = np.sqrt(
            np.mean(sequence**2, dtype=np.float64)
        )

        assert np.isfinite(rms) and rms > 0

        sequence /= rms

        assert sequence.shape == (
            TIMEPOINTS, 1,
            FMRI_SIZE, FMRI_SIZE, FMRI_SIZE
        )

        assert np.isfinite(sequence).all()

        return sequence.astype(np.float16), tr

def prepare_participant(row):

    dataset_folder = ROOT / "Datasets" / row.Dataset

    t1_source = (
        dataset_folder / row.T1_File
        if row.T1_File else None
    )

    fmri_source = dataset_folder / row.fMRI_File

    source_files = [fmri_source]

    if t1_source is not None:
        source_files.append(t1_source)

    signature = "|".join(
        f"{p}|{p.stat().st_size}|{p.stat().st_mtime_ns}"
        for p in source_files
    )

    key = hashlib.sha256(
        (
            "External_TTA_Input_v1|"
            + signature
            + "|96|32|128|2.0|5"
        ).encode()
    ).hexdigest()[:24]

    path = CACHE / f"{key}.npz"

    if not path.exists():

        t1 = (
            prepare_t1(t1_source)
            if t1_source is not None else
            np.zeros(
                (1, T1_SIZE, T1_SIZE, T1_SIZE),
                dtype=np.float16
            )
        )

        fmri, tr = prepare_fmri(fmri_source)

        mask = np.array(
            [t1_source is not None, True],
            dtype=bool
        )

        temporary = LOCAL / f"{key}.npz"

        np.savez(
            temporary,
            T1=t1,
            fMRI=fmri,
            Mask=mask,
            Original_TR=tr
        )

        partial = path.with_name(path.name + ".part")

        shutil.copyfile(temporary, partial)
        os.replace(partial, path)

        temporary.unlink(missing_ok=True)

    with np.load(path, allow_pickle=False) as data:

        t1 = data["T1"].astype(np.float32)
        fmri = data["fMRI"].astype(np.float32)
        mask = data["Mask"].astype(bool)
        tr = float(data["Original_TR"])

    assert t1.shape == (1, 96, 96, 96)
    assert fmri.shape == (128, 1, 32, 32, 32)
    assert np.isfinite(t1).all()
    assert np.isfinite(fmri).all()
    assert mask.tolist() == [bool(row.T1_File), True]

    return (
        torch.from_numpy(t1)[None].to(DEVICE),
        torch.from_numpy(fmri)[None].to(DEVICE),
        torch.from_numpy(mask)[None].to(DEVICE),
        tr,
        path
    )

external_records = []
for row in tqdm(external.itertuples(index=False), total=len(external), desc="Preparing target MRI inputs"):
    t1, fmri, mask, tr, cache_path = prepare_participant(row)
    external_records.append({"Dataset": row.Dataset, "Participant_ID": row.Participant_ID, "Input_Cache": str(cache_path)})
    del t1, fmri, mask
external_inputs = pd.DataFrame(external_records)
save_csv(external_inputs, OUT / "External_Input_Manifest.csv")
META = ROOT / "Verified_Metadata"

def find_column(frame, aliases):

    normalize = lambda s: re.sub(
        r"[^a-z0-9]", "", str(s).lower()
    )

    lookup = {
        normalize(c): c
        for c in frame.columns
    }

    for alias in aliases:

        if normalize(alias) in lookup:
            return lookup[normalize(alias)]

    raise KeyError(
        f"Expected one of {aliases}. "
        f"Available columns: {list(frame.columns)}"
    )

def normalize_sex(value):

    mapping = {
        "male": "Male",
        "m": "Male",
        "0": "Male",
        "0.0": "Male",
        "female": "Female",
        "f": "Female",
        "1": "Female",
        "1.0": "Female"
    }

    return mapping.get(
        str(value).strip().lower(), np.nan
    )

metadata = []

for dataset, filename in [
    ("PEARL_Neuro", "PEARL_Imaging_Metadata.csv"),
    ("Parkinsons", "Parkinsons_Imaging_Metadata.csv")
]:

    frame = pd.read_csv(
        META / filename,
        dtype={"Participant_ID": str}
    )

    age_column = find_column(
        frame, ["age", "age_years", "age_at_scan"]
    )

    sex_column = find_column(
        frame, ["sex", "gender"]
    )

    result = pd.DataFrame({
        "Dataset": dataset,
        "Participant_ID":
            frame.Participant_ID.map(normalize_id),
        "Age": pd.to_numeric(
            frame[age_column], errors="coerce"
        ),
        "Sex": frame[sex_column].map(normalize_sex)
    })

    if dataset == "PEARL_Neuro":

        carrier_column = find_column(
            frame, ["APOE4_Carrier"]
        )

        carrier = pd.to_numeric(
            frame[carrier_column], errors="coerce"
        )

        assert carrier.isin([0, 1]).all()

        result["Clinical_Group"] = carrier.map({
            0: "APOE4 Non-carrier",
            1: "APOE4 Carrier"
        })

    else:

        group_column = find_column(
            frame, ["group", "diagnosis", "clinical_group"]
        )

        result["Clinical_Group"] = (
            frame[group_column].astype(str)
        )

    metadata.append(result)

metadata = pd.concat(metadata, ignore_index=True)

assert not metadata.duplicated([
    "Dataset", "Participant_ID"
]).any()

external_metadata = external_inputs.merge(metadata, on=["Dataset", "Participant_ID"], how="left", validate="one_to_one")
assert external_metadata.Age.between(18, 110).all()
assert external_metadata.Sex.isin(["Male", "Female"]).all()
assert external_metadata.Clinical_Group.notna().all()
save_csv(external_metadata[["Dataset", "Participant_ID", "Age", "Sex", "Clinical_Group"]], OUT / "External_Metadata.csv")
