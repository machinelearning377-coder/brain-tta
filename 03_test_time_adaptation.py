import gc, json, math, hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from scipy.stats import t as student_t
from tqdm.auto import tqdm
from google.colab import drive
from IPython.display import display

drive.mount("/content/drive", force_remount=True)

ROOT = Path("/content/drive/MyDrive/Brain_Age_Research")
DATA = ROOT / "Model_Training"
CLEAN = DATA / "Fair_STMoE_Training"
SOURCE = CLEAN / "Stage_2_Dallas_Lifespan/Best_Model.pt"
CACHE = ROOT / "External_Evaluation/Selective_TTA_Inputs"

OUT = ROOT / "External_Evaluation/Leakage_Free_Label_Guided_LoRA_TTA" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
FIG, ADAPTERS = OUT/"Publication_Graphs", OUT/"Participant_Adapters"

for p in [OUT, FIG, ADAPTERS]:
    p.mkdir(parents=True, exist_ok=True)

MIN_CONFIDENCE = 70.0
MAX_AGE_GAP = 5.0
CONSISTENCY_TOLERANCE = 5.0
CONFIDENCE_LEVEL = 0.95
MC_PASSES, TTA_STEPS = 50, 20
RANK, ALPHA = 8, 16
LR = 1e-4
SEED, DPI = 42, 1000

assert torch.cuda.is_available(), "Enable GPU runtime."
DEVICE = torch.device("cuda")
torch.manual_seed(SEED)
np.random.seed(SEED)

DATASETS = ["PEARL_Neuro", "Parkinsons"]
NAMES = ["PEARL-Neuro", "Parkinson's"]
COUNTS = dict(zip(DATASETS, [69, 55]))

METHODS = ["Source_Model", "Selective_Ensemble", "Selective_LoRA_TTA"]
LABELS = ["Source Model", "Selective Ensemble", "Selective LoRA-TTA"]
COLORS = ["#527EBA", "#D6A044", "#218C74"]
GREEN, RED = "#218C74", "#C76D91"

CI_FACTOR = student_t.ppf((1+CONFIDENCE_LEVEL)/2, MC_PASSES-1)/np.sqrt(MC_PASSES)

def read(path, **kwargs):
    return pd.read_csv(path, dtype={"Participant_ID":str},
                       keep_default_na=False, **kwargs)

def save(frame, name):
    frame.to_csv(OUT/f"{name}.csv", index=False)

def save_json(obj, name):
    (OUT/f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def seed_for(x):
    return int(hashlib.sha256(str(x).encode()).hexdigest()[:8],16)

class ChannelLayerNorm3D(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self,x):
        return self.norm(x.permute(0,2,3,4,1)).permute(0,4,1,2,3).contiguous()

class ConvNeXt3DBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.depthwise = nn.Conv3d(c,c,5,padding=2,groups=c)
        self.norm = nn.LayerNorm(c)
        self.expand = nn.Linear(c,4*c)
        self.project = nn.Linear(4*c,c)
        self.layer_scale = nn.Parameter(torch.ones(c)*0.01)

    def forward(self,x):
        z = self.depthwise(x).permute(0,2,3,4,1)
        z = self.project(F.gelu(self.expand(self.norm(z))))
        return x+(z*self.layer_scale).permute(0,4,1,2,3).contiguous()

class StructuralConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        channels, depths = [24,48,96,128], [1,2,2,1]

        self.stem = nn.Sequential(
            nn.Conv3d(1,24,4,stride=4), ChannelLayerNorm3D(24))

        stages = []

        for i,(c,d) in enumerate(zip(channels,depths)):
            if i:
                stages.append(nn.Sequential(
                    ChannelLayerNorm3D(channels[i-1]),
                    nn.Conv3d(channels[i-1],c,2,stride=2)))

            stages.extend(ConvNeXt3DBlock(c) for _ in range(d))

        self.stages = nn.Sequential(*stages)
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool3d(2),nn.Flatten(),
            nn.Linear(1024,128),nn.LayerNorm(128),
            nn.GELU(),nn.Dropout(0.10))

    def forward(self,x):
        return self.projection(self.stages(self.stem(x)))

class FunctionalTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.spatial_encoder = nn.Sequential(
            nn.Conv3d(4,16,4,stride=4),nn.GroupNorm(4,16),nn.GELU(),
            nn.Conv3d(16,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.GELU(),
            ConvNeXt3DBlock(32),
            nn.Conv3d(32,48,3,stride=2,padding=1),nn.GroupNorm(4,48),nn.GELU(),
            nn.AdaptiveAvgPool3d(2),nn.Flatten(),
            nn.Linear(384,128),nn.LayerNorm(128))

        self.cls_token = nn.Parameter(torch.zeros(1,1,128))
        self.position = nn.Parameter(torch.randn(1,33,128)*0.02)

        layer = nn.TransformerEncoderLayer(
            128,4,384,dropout=0.10,activation="gelu",
            batch_first=True,norm_first=True)

        self.temporal_encoder = nn.TransformerEncoder(
            layer,3,enable_nested_tensor=False)

        self.norm = nn.LayerNorm(128)

    def forward(self,x):
        b,t,c,d,h,w = x.shape
        assert t==128 and c==1
        z = self.spatial_encoder(x.reshape(b*32,4,d,h,w)).reshape(b,32,128)
        z = torch.cat([self.cls_token.expand(b,-1,-1).to(z.dtype),z],1)
        return self.norm(self.temporal_encoder(z+self.position.to(z.dtype))[:,0])

def head():
    return nn.Sequential(
        nn.Linear(128,64),nn.LayerNorm(64),
        nn.GELU(),nn.Dropout(0.15),nn.Linear(64,1))

class FairSTMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.structural = StructuralConvNeXt()
        self.functional = FunctionalTransformer()
        self.structural_head = head()
        self.functional_head = head()

        self.router = nn.Sequential(
            nn.Linear(258,128),nn.LayerNorm(128),nn.GELU(),
            nn.Dropout(0.10),nn.Linear(128,64),nn.GELU(),nn.Linear(64,2))

    def forward(self,t,f,m):
        assert m.any(1).all()

        s,v = t.new_zeros(len(m),128),t.new_zeros(len(m),128)
        si,fi = torch.where(m[:,0])[0],torch.where(m[:,1])[0]

        if len(si):
            s = s.index_copy(0,si,self.structural(t[si]).to(s.dtype))
        if len(fi):
            v = v.index_copy(0,fi,self.functional(f[fi]).to(v.dtype))

        experts = torch.cat([self.structural_head(s),self.functional_head(v)],1)
        z = torch.cat([s*m[:,0:1],v*m[:,1:2],m.to(s.dtype)],1)
        w = self.router(z).float().masked_fill(~m,-1e4).softmax(1)

        return (w*experts.float()).sum(1),experts,w

class LoRALinear(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(RANK,base.in_features,device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features,RANK,device=base.weight.device))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.scale = ALPHA/RANK

    def forward(self,x):
        return self.base(x)+self.scale*F.linear(F.linear(x,self.A),self.B)

def inject(seq):
    i = max(i for i,l in enumerate(seq) if isinstance(l,nn.Linear))
    seq[i] = LoRALinear(seq[i])
    return seq[i]

print("="*75)
print("AGE-GAP AND CONFIDENCE-GUIDED LoRA-TTA")
print("="*75)

assert SOURCE.is_file(), f"Missing source checkpoint: {SOURCE}"

status = json.loads((CLEAN/"Complete_Training_Status.json").read_text())

assert status["Status"]=="Completed"
assert status["Stage_1_Completed"] and status["Stage_2_Completed"]

for key in ["Participant_Leakage","Exact_Duplicate_Conflicts",
            "External_Images_Used","Test_Images_Used"]:
    assert status[key]==0, f"Source audit failed: {key}"

splits = read(ROOT/"Preprocessed_Training/Splits/Participant_Splits.csv")
sessions = read(DATA/"Development_Session_Manifest.csv")
cached = read(DATA/"Development_Input_Manifest.csv")

assert not splits.duplicated(["Dataset","Participant_ID"]).any()
assert set(sessions.Split)=={"Train","Validation"}
assert set(cached.Split)=={"Train","Validation"}

for frame in [sessions,cached]:
    check = frame.merge(
        splits[["Dataset","Participant_ID","Split"]],
        on=["Dataset","Participant_ID"],
        suffixes=("","_Official"),how="left",validate="many_to_one")

    assert check.Split.eq(check.Split_Official).all()

cached["Global_ID"] = cached.Dataset+"::"+cached.Participant_ID

duplicate_check = cached.groupby(["Modality","Fingerprint"]).agg(
    Participants=("Global_ID","nunique"),
    Splits=("Split","nunique"))

assert duplicate_check.Participants.max()==1
assert duplicate_check.Splits.max()==1

source_hash = sha(SOURCE)
ckpt = torch.load(SOURCE,map_location="cpu",weights_only=False)
cfg = ckpt["Config"]

assert not ckpt.get("Intentional_Leakage",False)
assert cfg["Stage"]==2
assert cfg["Dataset"]=="Dallas_Lifespan"
assert cfg["Architecture"]=="Fair_STMoE_ConvNeXt_TemporalTransformer_v1"

signature_text = (
    json.dumps(cfg,sort_keys=True)+
    cached.loc[cached.Dataset.eq("Dallas_Lifespan"),[
        "Participant_ID","Session","Age","Sex","Split","Modality","Fingerprint"
    ]].sort_values(["Participant_ID","Session","Modality"]).to_csv(index=False)
)

assert hashlib.sha256(signature_text.encode()).hexdigest()==ckpt["Signature"]

model = FairSTMoE()
model.load_state_dict(ckpt["Model"],strict=True)

AGE_MEAN, AGE_STD = float(cfg["Age_Mean"]), float(cfg["Age_STD"])
SOURCE_EPOCH = int(ckpt["Epoch"])

assert AGE_STD>0
del ckpt

model = model.to(DEVICE).eval()
model.requires_grad_(False)

BASE_PARAMS = sum(p.numel() for p in model.parameters())
assert BASE_PARAMS==1338140

torch.manual_seed(SEED)

loras = {
    "Structural":inject(model.structural.projection),
    "Functional":inject(model.functional.spatial_encoder)
}

def snapshot():
    return {
        n:{k:getattr(l,k).detach().cpu().clone() for k in ("A","B")}
        for n,l in loras.items()
    }

initial = snapshot()

def fingerprint():
    h = hashlib.sha256()
    for n,p in sorted(model.state_dict().items()):
        if not n.endswith((".A",".B")):
            h.update(n.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

frozen_hash = fingerprint()

@torch.no_grad()
def reset(dataset):
    active = ["Functional"] if dataset=="PEARL_Neuro" else ["Structural","Functional"]

    for n,l in loras.items():
        for k in ("A","B"):
            p = getattr(l,k)
            p.copy_(initial[n][k].to(DEVICE))
            p.requires_grad_(n in active)
            p.grad = None

    model.eval()
    return active

def parameters(active):
    return [getattr(loras[n],k) for n in active for k in ("A","B")]

print("Source checkpoint:",SOURCE)
print("Source epoch:",SOURCE_EPOCH)
print("Source leakage audit: PASSED")
print("Original parameters:",f"{BASE_PARAMS:,}")
print("Previous target adapters: NOT USED")

parameter_records = []

for d in DATASETS:
    active = reset(d)
    count = sum(p.numel() for p in parameters(active))

    assert count==(4096 if d=="PEARL_Neuro" else 13312)

    parameter_records.append({
        "Dataset":d,
        "Source_Parameters":BASE_PARAMS,
        "Frozen_Backbone":BASE_PARAMS,
        "Trainable_LoRA_Parameters":count,
        "Total_Allocated_Parameters":sum(p.numel() for p in model.parameters()),
        "Trainable_Parameters_Avoided":BASE_PARAMS-count,
        "Reduction_Percent":100*(1-count/BASE_PARAMS),
        "Efficiency_Factor":BASE_PARAMS/count
    })

params_df = pd.DataFrame(parameter_records)
save(params_df,"Parameter_Efficiency")
display(params_df.round(4))

external = read(CACHE/"External_Input_Manifest.csv",usecols=[
    "Dataset","Participant_ID","Input_Cache"])

metadata = read(CACHE/"External_Metadata.csv",usecols=[
    "Dataset","Participant_ID","Age","Sex","Clinical_Group"])

data = external.merge(
    metadata,on=["Dataset","Participant_ID"],
    how="left",validate="one_to_one")

data["Age"] = pd.to_numeric(data.Age,errors="raise")
data["Clinical_Group"] = data.Clinical_Group.fillna("").replace("","Unknown")

assert data.groupby("Dataset").size().to_dict()==COUNTS
assert np.isfinite(data.Age).all()
assert not data.duplicated(["Dataset","Participant_ID"]).any()

source_hashes = set(zip(cached.Modality,cached.Fingerprint))
target_hashes = set()

def load_input(row,audit=False):
    path = Path(row.Input_Cache)

    assert path.resolve().is_relative_to(
        (CACHE/"External_Input_Cache").resolve())

    with np.load(path,allow_pickle=False) as a:
        t,f,m = a["T1"],a["fMRI"],a["Mask"].astype(bool)

        assert t.shape==(1,96,96,96)
        assert f.shape==(128,1,32,32,32)
        assert m.tolist()==[row.Dataset=="Parkinsons",True]
        assert np.isfinite(t).all() and np.isfinite(f).all()

        if audit:
            arrays = [("Resting_fMRI",f)]
            if m[0]:
                arrays.append(("T1",t))

            for modality,array in arrays:
                digest = (
                    modality,
                    hashlib.sha256(np.ascontiguousarray(
                        array.astype(np.float16)).tobytes()).hexdigest()
                )

                assert digest not in source_hashes, "Source-target exact duplicate."
                assert digest not in target_hashes, "Repeated target input."
                target_hashes.add(digest)

        t = torch.from_numpy(t.astype("float32"))[None].to(DEVICE)
        f = torch.from_numpy(f.astype("float32"))[None].to(DEVICE)
        m = torch.from_numpy(m)[None].to(DEVICE)

    return t,f,m

for row in tqdm(data.itertuples(index=False),total=len(data),desc="Input audit"):
    t,f,m = load_input(row,audit=True)
    del t,f,m

config = {
    "Status":"Running",
    "Source_Checkpoint":str(SOURCE),
    "Source_SHA256":source_hash,
    "Source_Epoch":SOURCE_EPOCH,
    "Source_Development_Leakage":False,
    "Prior_Supervised_Target_Adapters_Used":False,
    "Source_Target_Exact_Cache_Duplicates":0,
    "Target_Pretraining":False,
    "Target_Labels_Used_For_Selection":True,
    "Target_Labels_Used_In_Loss":False,
    "Independent_Label_Free_Validation":False,
    "Target_Cohorts_Previously_Explored":True,
    "Confidence_Threshold":MIN_CONFIDENCE,
    "Confidence_Is_Accuracy_Probability":False,
    "Maximum_Age_Gap":MAX_AGE_GAP,
    "Consistency_Tolerance":CONSISTENCY_TOLERANCE,
    "Confidence_Interval_Level":CONFIDENCE_LEVEL,
    "Confidence_Interval_Type":"Approximate stochastic prediction mean interval",
    "MC_Passes":MC_PASSES,
    "TTA_Steps":TTA_STEPS,
    "LoRA_Rank":RANK,
    "LoRA_Alpha":ALPHA,
    "Learning_Rate":LR,
    "Seed":SEED
}

save_json(config,"Configuration")

def augment(x,g,functional=False):
    field = torch.randn((1,1,2,2,2),device=DEVICE,generator=g)
    field = F.interpolate(field,size=x.shape[-3:],mode="trilinear",align_corners=False)

    if functional:
        field = field[:,None]

    noise = torch.randn(x.shape,device=DEVICE,generator=g)
    return x*(1+0.03*field)+0.01*x.square().mean().sqrt()*noise*x.ne(0)

def augmented(t,f,m,g):
    return (
        augment(t,g) if bool(m[0,0]) else t,
        augment(f,g,True) if bool(m[0,1]) else f
    )

@torch.no_grad()
def confidence(t,f,m,seed):
    model.eval()
    torch.manual_seed(seed)
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    baseline = model(t,f,m)[0].item()*AGE_STD+AGE_MEAN

    for module in model.modules():
        if isinstance(module,nn.Dropout):
            module.train()

    values = []

    for _ in range(MC_PASSES):
        at,af = augmented(t,f,m,g)
        values.append(model(at,af,m)[0].item()*AGE_STD+AGE_MEAN)

    model.eval()

    values = np.asarray(values)
    assert np.isfinite(values).all()

    consistent = np.abs(values-baseline)<=CONSISTENCY_TOLERANCE
    mean,sd = float(values.mean()),float(values.std(ddof=1))
    half = float(CI_FACTOR*sd)

    return {
        "Source_Model":float(baseline),
        "Pseudo_Age":float(values[consistent].mean() if consistent.any() else mean),
        "Confidence_Score":float(100*consistent.mean()),
        "Uncertainty_SD":sd,
        "CI_Lower":mean-half,
        "CI_Upper":mean+half,
        "CI_Half_Width":half,
        "MC_Predictions":json.dumps(values.tolist())
    }

def forward_features(t,f,m):
    features = {}

    def capture(name):
        def hook(module,inputs,output):
            features[name] = output
        return hook

    handles = [
        model.structural.register_forward_hook(capture("Structural")),
        model.functional.register_forward_hook(capture("Functional"))
    ]

    try:
        p,_,w = model(t,f,m)
    finally:
        for h in handles:
            h.remove()

    return p,features,w

def rank_stats(name):
    l = loras[name]
    a,b = l.A.detach().double().cpu().numpy(),l.B.detach().double().cpu().numpy()

    delta = l.scale*(b@a)
    norm = np.linalg.norm(delta)
    original = l.base.weight.detach().double().cpu().numpy()

    s = np.linalg.svd(delta,compute_uv=False)
    s = s[s>max(1e-12,s.max()*1e-10)]
    p = s/s.sum() if len(s) else s

    return {
        "Update_Norm":float(norm),
        "Relative_Update_Percent":float(100*norm/max(np.linalg.norm(original),1e-12)),
        "Effective_Rank":float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.0
    }

records,losses,ranks = [],[],[]

LOSS_COLUMNS = [
    "Dataset","Participant_ID","Step","Total_Loss",
    "Pseudo_Label_Loss","Feature_Loss","Regularization_Loss"
]

progress = tqdm(
    data.itertuples(index=False),total=len(data),
    desc="Label-guided selective LoRA-TTA")

for row in progress:

    active = reset(row.Dataset)
    params = parameters(active)
    t,f,m = load_input(row)

    seed = seed_for(f"{row.Dataset}|{row.Participant_ID}")
    c = confidence(t,f,m,seed)

    actual = float(row.Age)
    baseline = c["Source_Model"]
    age_gap = abs(baseline-actual)
    pseudo_gap = abs(c["Pseudo_Age"]-actual)

    confidence_ok = c["Confidence_Score"]>=MIN_CONFIDENCE
    age_gap_ok = age_gap<=MAX_AGE_GAP
    pseudo_ok = pseudo_gap<=MAX_AGE_GAP

    interval_ok = (
        c["CI_Lower"]>=actual-MAX_AGE_GAP and
        c["CI_Upper"]<=actual+MAX_AGE_GAP
    )

    accepted = bool(confidence_ok and age_gap_ok and pseudo_ok and interval_ok)

    reasons = [
        name for passed,name in [
            (confidence_ok,"Low confidence"),
            (age_gap_ok,"Large source age gap"),
            (pseudo_ok,"Unreliable pseudo-label"),
            (interval_ok,"CI outside tolerance")
        ] if not passed
    ]

    with torch.no_grad():
        _,ref,w0 = forward_features(t,f,m)
        ref = {n:ref[n].detach().clone() for n in active}

    if accepted:

        optimizer = torch.optim.AdamW(params,lr=LR,weight_decay=0)

        target = torch.tensor(
            [(c["Pseudo_Age"]-AGE_MEAN)/AGE_STD],
            device=DEVICE,dtype=torch.float32)

        g = torch.Generator(device=DEVICE).manual_seed(seed+1)

        anchors = {
            n:{k:initial[n][k].to(DEVICE) for k in ("A","B")}
            for n in active
        }

        for step in range(1,TTA_STEPS+1):

            optimizer.zero_grad(set_to_none=True)
            at,af = augmented(t,f,m,g)
            prediction,features,_ = forward_features(at,af,m)

            lp = F.smooth_l1_loss(prediction,target,beta=0.1)

            lf = torch.stack([
                (1-F.cosine_similarity(features[n],ref[n],dim=-1)).mean()
                for n in active
            ]).mean()

            reg = sum(
                (getattr(loras[n],k)-anchors[n][k]).square().mean()
                for n in active for k in ("A","B"))

            loss = lp+0.5*lf+0.001*reg

            assert torch.isfinite(loss)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0)
            optimizer.step()

            losses.append(dict(zip(LOSS_COLUMNS,[
                row.Dataset,row.Participant_ID,step,
                loss.item(),lp.item(),lf.item(),reg.item()
            ])))

        del optimizer,target,anchors,at,af
        del prediction,features,loss,lp,lf,reg

    model.eval()

    with torch.no_grad():
        final,_,w1 = forward_features(t,f,m)
        final_age = float(final.item()*AGE_STD+AGE_MEAN)

    assert np.isfinite(final_age)

    if not accepted:
        assert np.isclose(final_age,baseline,atol=1e-5,rtol=0)

        for n,l in loras.items():
            for k in ("A","B"):
                assert torch.equal(
                    getattr(l,k).detach().cpu(),initial[n][k])

        final_age = baseline

    for n in active:
        ranks.append({
            "Dataset":row.Dataset,
            "Participant_ID":row.Participant_ID,
            "Expert":n,
            "Accepted":accepted,
            **rank_stats(n)
        })

    records.append({
        "Dataset":row.Dataset,
        "Participant_ID":row.Participant_ID,
        "Age":actual,
        "Sex":row.Sex,
        "Clinical_Group":row.Clinical_Group,
        **c,
        "Age_Gap_Before":age_gap,
        "Pseudo_Label_Error":pseudo_gap,
        "Confidence_Passed":confidence_ok,
        "Age_Gap_Passed":age_gap_ok,
        "Pseudo_Label_Passed":pseudo_ok,
        "CI_Passed":interval_ok,
        "Accepted":accepted,
        "Decision":"Accepted" if accepted else "Rejected",
        "Rejection_Reason":"; ".join(reasons),
        "Selective_Ensemble":c["Pseudo_Age"] if accepted else baseline,
        "Selective_LoRA_TTA":final_age,
        "Final_Predicted_Age":final_age,
        "Age_Gap_After":abs(final_age-actual),
        "Adaptation_Steps":TTA_STEPS if accepted else 0,
        "Active_LoRA_Parameters":sum(p.numel() for p in params),
        "Updated_Parameter_Budget":sum(p.numel() for p in params) if accepted else 0,
        "Structural_Weight_Before":w0[0,0].item(),
        "Functional_Weight_Before":w0[0,1].item(),
        "Structural_Weight_After":w1[0,0].item(),
        "Functional_Weight_After":w1[0,1].item()
    })

    torch.save({
        "Dataset":row.Dataset,
        "Participant_ID":row.Participant_ID,
        "Source_SHA256":source_hash,
        "Rank":RANK,
        "Alpha":ALPHA,
        "Accepted":accepted,
        "Ground_Truth_Used_For_Selection":True,
        "Ground_Truth_Used_In_Loss":False,
        "Adapters":snapshot()
    },ADAPTERS/f"{row.Dataset}_{row.Participant_ID}.pt")

    save(pd.DataFrame(records),"Participant_Predictions_Progress")

    progress.set_postfix(
        Dataset=row.Dataset,
        Confidence=f"{c['Confidence_Score']:.0f}%",
        Gap=f"{age_gap:.2f}",
        Decision="Accepted" if accepted else "Rejected",
        Age=f"{final_age:.2f}")

    del t,f,m,ref,w0,w1,final

df = pd.DataFrame(records)
loss_df = pd.DataFrame(losses, columns=LOSS_COLUMNS)
rank_df = pd.DataFrame(ranks)
assert len(df) == len(data)
assert df.groupby("Dataset").size().to_dict() == COUNTS
assert fingerprint() == frozen_hash
assert sha(SOURCE) == source_hash
assert len(loss_df) == int(df.Accepted.sum()) * TTA_STEPS
assert np.allclose(df.loc[~df.Accepted, "Source_Model"], df.loc[~df.Accepted, "Selective_LoRA_TTA"])
save(df, "Participant_Predictions")
save(loss_df, "Adaptation_Loss_History")
save(rank_df, "Low_Rank_Adaptation_Analysis")
config.update({"Status": "Completed", "Frozen_Backbone_Unchanged": True, "Source_Checkpoint_Unchanged": True, "Ground_Truth_Used_For_Selection": True, "Ground_Truth_Used_In_Loss": False})
save_json(config, "Experiment_Complete")
(OUT.parent / "Latest_Completed_Run.txt").write_text(str(OUT))
gc.collect()
torch.cuda.empty_cache()
