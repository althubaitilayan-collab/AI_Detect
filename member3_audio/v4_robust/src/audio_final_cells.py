# %% CELL 1 — Mount Drive + extract BOTH audio datasets
import os, shutil, zipfile
from google.colab import drive
drive.mount('/content/drive')

# NOTE: this is the ~835 MB audio zip in MyDrive (NOT the 3 GB frames zip inside AI_Detect_v2)
AUDIO_ZIP = '/content/drive/MyDrive/data_v2.zip'
EXTRA_ZIP = '/content/drive/MyDrive/AI_Detect_v2/extra_audio.zip'

def extract_fixed(zip_path, extract_to):
    with zipfile.ZipFile(zip_path, 'r') as z:
        for info in z.infolist():
            info.filename = info.filename.replace('\\', '/')     # Windows backslashes -> Linux
            z.extract(info, extract_to)

for d in ['/content/data', '/content/extra_audio']:
    if os.path.exists(d):
        shutil.rmtree(d)

print("Extracting original audio..."); extract_fixed(AUDIO_ZIP, '/content/')
print("Extracting extra audio...");    extract_fixed(EXTRA_ZIP, '/content/')

for split in ['train', 'test']:
    for cls in ['real', 'fake']:
        folder = f'/content/data/audio/{split}/{cls}'
        n = len([f for f in os.listdir(folder) if f.endswith('.npy')]) if os.path.exists(folder) else None
        print(f"  {'✅' if n else '❌'} {folder} -> {n} .npy files")
for src in ['v1_social', 'fakeavceleb_extra']:
    print(f"  {'✅' if os.path.exists(f'/content/extra_audio/{src}/manifest.csv') else '❌'} extra_audio/{src}/manifest.csv")


# %% CELL 2 — Build metadata, remove leakage, split by IDENTITY (train / val / held-out-identities test)
import os, glob, random, re, hashlib, json, subprocess, shutil, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import soundfile as sf
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device: {device}")

BASE = '/content/data/audio'
EXTRA = '/content/extra_audio'
SR = 16000
MAX_LEN = 4 * SR                 # every clip -> one fixed 4-second window
HOLDOUT_CODEC = 'youtube'        # this codec is NEVER used for training -> clean "unseen platform" test

# ---------- helpers ----------
def load_wave(path):
    a = np.squeeze(np.asarray(np.load(path), dtype=np.float32))
    if a.ndim > 1:
        a = a.mean(axis=int(np.argmin(a.shape)))
    return a

def fix_length(w, rng=None):
    """Crop to MAX_LEN (random offset if rng given, else first window); TILE short clips (no zero padding)."""
    n = len(w)
    if n > MAX_LEN:
        start = int(rng.integers(0, n - MAX_LEN + 1)) if rng is not None else 0
        return w[start:start + MAX_LEN]
    if n < MAX_LEN:
        return np.pad(w, (0, MAX_LEN - n), mode='wrap')
    return w

def wav_window(path, rng=None):
    w, sr = sf.read(path, dtype='float32', always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    return fix_length(w, rng)

def group_key(path):
    """Identity key, e.g. 'fakeavceleb_id00076' (same format as the extra manifests' 'group' column, lower-cased)."""
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r'(id\d+)', name, flags=re.I)
    if m:
        return f"{name.split('_')[0]}_{m.group(1)}".lower()
    return re.sub(r'([_\-\s]*\d+)+$', '', name).lower()

CODEC_SUFFIX = re.compile(r'__(mp3|phone|whatsapp|youtube)$')
def clip_stem(path):
    return CODEC_SUFFIX.sub('', os.path.splitext(os.path.basename(path))[0]).lower()

# ---------- original audio (.npy) ----------
def load_split(split):
    items = []
    for cls, label in [('real', 0), ('fake', 1)]:
        for f in sorted(glob.glob(f'{BASE}/{split}/{cls}/*.npy')):
            items.append((f, label))
    return items

trainval_files, test_files = load_split('train'), load_split('test')
print(f"Original audio: train+val pool {len(trainval_files)} | official test {len(test_files)} (expected 1565 / 435)")
print("Sample original names -> identity key:")
for p, _ in trainval_files[:3]:
    print("  ", os.path.basename(p)[:90], "->", group_key(p))

# ---------- extra audio (.wav) from the two manifests ----------
frames = []
for src in ['v1_social', 'fakeavceleb_extra']:
    m = pd.read_csv(f'{EXTRA}/{src}/manifest.csv')
    m['path'] = m['path'].str.replace('\\', '/', regex=False).map(lambda p: '/content/' + p)
    frames.append(m)
extra = pd.concat(frames, ignore_index=True)
exists = extra['path'].map(os.path.exists)
print(f"\nExtra audio: {len(extra)} rows, {int((~exists).sum())} missing files")
extra = extra[exists].copy()
extra['label'] = extra['label'].astype(int)
extra['group'] = extra['group'].str.lower().str.strip()
extra['stem'] = extra['path'].map(clip_stem)

print("\nCodec x label (a codec that is almost all-real or all-fake would be a shortcut):")
ct = pd.crosstab(extra['codec'], extra['label'])
print(ct)
for codec, row in ct.iterrows():
    frac_fake = row.get(1, 0) / max(row.sum(), 1)
    if frac_fake < 0.35 or frac_fake > 0.65:
        print(f"⚠️ codec '{codec}' is {frac_fake:.0%} fake -> label/codec correlation, be careful")

# ---------- leakage rules ----------
G_test = {group_key(p) for p, _ in test_files}
G_tv = {group_key(p) for p, _ in trainval_files}
stems_test = {os.path.splitext(os.path.basename(p))[0].lower() for p, _ in test_files}

bad = extra['group'].isin(G_test) | extra['stem'].isin(stems_test)
print(f"\nExtra clips whose identity/clip appears in the OFFICIAL TEST set (dropped): {int(bad.sum())} of {len(extra)}")
extra = extra[~bad].copy()
assert len(extra) > 100, "Almost all extra data overlaps the official test set - check filename formats."

# ---------- held-out identities (never trained on, never used for threshold) ----------
rng = np.random.default_rng(SEED)
groups_all = sorted(extra['group'].unique())
cand = sorted(set(groups_all) - G_tv)                      # identities not in the original train pool either
pool = cand if len(cand) >= 30 else groups_all
n_held = min(len(pool), max(10, int(0.15 * len(groups_all))))
held = set(rng.choice(pool, n_held, replace=False))
if len(cand) < 30:
    print(f"⚠️ Only {len(cand)} extra identities are new; held-out identities may also appear in the original train pool,")
    print("   so their clips are REMOVED from the original train pool to keep the held-out test identity-disjoint.")
removed = [x for x in trainval_files if group_key(x[0]) in held]
trainval_files = [x for x in trainval_files if group_key(x[0]) not in held]
print(f"Held-out identities: {len(held)} | original train clips removed because of them: {len(removed)}")

extra_held = extra[extra['group'].isin(held)].copy()
extra_rest = extra[~extra['group'].isin(held)]
extra_rest = extra_rest[extra_rest['codec'] != HOLDOUT_CODEC]     # keep one codec completely unseen

# ---------- train/val split (by identity) for both sources ----------
def group_split(paths, labels, groups, test_size=0.15):
    groups = np.asarray(groups)
    counts = pd.Series(groups).value_counts()
    if len(counts) < 20 or counts.iloc[0] > 0.25 * len(paths):
        print("⚠️ identity groups look degenerate (fewer than 20 groups, or one group > 25% of the data) -> per-file random split")
        groups = np.asarray(paths)
    else:
        print(f"   identity split OK: {len(counts)} groups, largest has {counts.iloc[0]} clips")
    return next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED).split(paths, labels, groups))

o_paths = [p for p, _ in trainval_files]; o_labels = np.array([l for _, l in trainval_files])
tr_i, va_i = group_split(o_paths, o_labels, [group_key(p) for p in o_paths])
train_files = [trainval_files[i] for i in tr_i]
val_files = [trainval_files[i] for i in va_i]

# exact-duplicate check (original audio only)
def wav_hash(p): return hashlib.md5(load_wave(p).tobytes()).hexdigest()
H = {p: wav_hash(p) for p, _ in train_files + val_files + test_files}
h_test = {H[p] for p, _ in test_files}; h_train = {H[p] for p, _ in train_files}
train_files = [x for x in train_files if H[x[0]] not in h_test]
val_files = [x for x in val_files if H[x[0]] not in h_test and H[x[0]] not in h_train]

e_tr_i, e_va_i = group_split(extra_rest['path'].tolist(), extra_rest['label'].values, extra_rest['group'].values, 0.10)
extra_train = extra_rest.iloc[e_tr_i].reset_index(drop=True)
extra_val = extra_rest.iloc[e_va_i].reset_index(drop=True)
extra_held = extra_held.reset_index(drop=True)

def summarize(name, labels):
    labels = np.asarray(labels)
    print(f"{name:26s}: {len(labels):5d} clips | real {int((labels==0).sum()):5d} | fake {int((labels==1).sum()):5d}")
print()
summarize("orig train", [l for _, l in train_files]); summarize("orig val", [l for _, l in val_files])
summarize("orig OFFICIAL test", [l for _, l in test_files])
summarize("extra train (no youtube)", extra_train['label']); summarize("extra val", extra_val['label'])
summarize("extra HELD-OUT identities", extra_held['label'])
print("Held-out codec mix:", extra_held['codec'].value_counts().to_dict())


# %% CELL 3 — Shortcut diagnostic on the original audio (length / loudness / bandwidth only)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

def trivial_features(p):
    w = load_wave(p)
    n = len(w); pk = np.abs(w).max() + 1e-9; rms = np.sqrt(np.mean(w ** 2))
    act = np.where(np.abs(w) > 0.02 * pk)[0]
    lead = act[0] / n if len(act) else 1.0
    trail = (n - 1 - act[-1]) / n if len(act) else 1.0
    zcr = np.mean(np.abs(np.diff(np.sign(w)))) / 2
    seg = w[:MAX_LEN]; spec = np.abs(np.fft.rfft(seg)) ** 2; freqs = np.fft.rfftfreq(len(seg), 1 / SR); tot = spec.sum() + 1e-12
    return [n / SR, pk, rms, rms / pk, lead, trail, zcr, spec[freqs > 4000].sum() / tot, (freqs * spec).sum() / tot]

Xf_tr = np.array([trivial_features(p) for p, _ in train_files + val_files]); yf_tr = np.array([l for _, l in train_files + val_files])
Xf_te = np.array([trivial_features(p) for p, _ in test_files]); yf_te = np.array([l for _, l in test_files])
pf = HistGradientBoostingClassifier(random_state=SEED).fit(Xf_tr, yf_tr).predict_proba(Xf_te)[:, 1]
print("--- Shortcut diagnostic (no deep model) ---")
print(f"Test accuracy: {accuracy_score(yf_te, pf >= 0.5):.4f} | Test ROC-AUC: {roc_auc_score(yf_te, pf):.4f}")
print("⚠️ Easy shortcuts exist in the original audio - rely on the held-out-identity results." if roc_auc_score(yf_te, pf) > 0.85
      else "✅ Trivial features are not very predictive. Good sign.")


# %% CELL 4 — Load wav2vec2 (frozen) and define the embedding function
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-base')
backbone = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base').to(device)
for p in backbone.parameters():
    p.requires_grad = False
backbone.eval()

def embed_arrays(X, bs=32):
    """Frozen backbone -> mean-pooled last hidden state (N, 768). Identical to the original pipeline."""
    outs = []
    for i in range(0, len(X), bs):
        inputs = feature_extractor([np.asarray(w) for w in X[i:i + bs]], sampling_rate=SR, return_tensors='pt', padding=True)
        with torch.no_grad():
            h = backbone(inputs.input_values.to(device)).last_hidden_state
        outs.append(h.mean(dim=1).cpu().numpy())
    return np.concatenate(outs)
print("✅ Backbone ready")


# %% CELL 5 — Real-world degradations + compute and CACHE all embeddings (slow; faster + RESUMABLE: safe to re-run)
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import fftconvolve, butter, sosfilt
assert shutil.which('ffmpeg'), "ffmpeg not found (run: !apt-get -y install ffmpeg)"

QUICK = False                         # True = fewer augmented training copies (faster, slightly less robust)
N_AUG_ORIG = 1 if QUICK else 2        # augmented copies per original training clip
N_AUG_EXTRA = 0 if QUICK else 1       # augmented copies per extra training clip (it already has real codec versions)

CODECS = {'mp3': ('libmp3lame', 'mp3'), 'aac': ('aac', 'adts'), 'opus': ('libopus', 'ogg'), 'vorbis': ('libvorbis', 'ogg')}

def codec_roundtrip(w, codec, kbps):
    enc, fmt = CODECS[codec]
    peak = float(np.abs(w).max()) + 1e-9; scale = max(1.0, peak / 0.95)
    raw = (w / scale).astype(np.float32).tobytes()
    e = subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0',
                        '-c:a', enc, '-b:a', f'{kbps}k', '-f', fmt, 'pipe:1'], input=raw, capture_output=True, check=True)
    d = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', 'pipe:0', '-f', 'f32le', '-ar', str(SR), '-ac', '1', 'pipe:1'],
                       input=e.stdout, capture_output=True, check=True)
    out = np.frombuffer(d.stdout, dtype=np.float32).copy() * scale
    return out[:len(w)] if len(out) >= len(w) else np.pad(out, (0, len(w) - len(out)))

def colored_noise(n, color, rng):
    white = rng.standard_normal(n).astype(np.float32)
    if color == 'white':
        return white
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n); freqs[0] = freqs[1]
    spec = spec * freqs ** (-0.5 if color == 'pink' else -1.0)      # pink: 1/f power, brown: 1/f^2 power
    x = np.fft.irfft(spec, n).astype(np.float32)
    return x / (x.std() + 1e-9)

def mix_at_snr(w, noise, snr_db):
    pw = np.mean(w ** 2) + 1e-12; pn = np.mean(noise ** 2) + 1e-12
    return (w + noise * np.sqrt(pw / (pn * 10 ** (snr_db / 10)))).astype(np.float32)

def babble(n, pool, rng, k=3):
    """Background chatter: sum of k shifted speech clips from the pool."""
    out = np.zeros(n, dtype=np.float32)
    for i in rng.integers(0, len(pool), k):
        out += np.roll(pool[i][:n], int(rng.integers(0, n)))
    return out

def add_reverb(w, rt60, rng):
    n = int(rt60 * SR); t = np.arange(n) / SR
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)            # exponentially decaying reflections (60 dB at rt60)
    rir = 0.15 * rir / (np.abs(rir).max() + 1e-9); rir[0] = 1.0       # direct path + weaker reflections
    out = fftconvolve(w, rir)[:len(w)]
    return (out * (np.sqrt(np.mean(w ** 2) + 1e-12) / (np.sqrt(np.mean(out ** 2)) + 1e-12))).astype(np.float32)

def band_limit(w, lo, hi):
    sos = butter(4, [lo, min(hi, SR / 2 - 100)], btype='band', fs=SR, output='sos')
    return sosfilt(sos, w).astype(np.float32)

ORDER = {'reverb': 0, 'band': 1, 'gain': 2, 'noise': 3, 'babble': 3, 'codec': 4}    # realistic chain order

def apply_ops(args):
    w, ops, seed, pool = args
    rng = np.random.default_rng(seed)
    out = w.astype(np.float32)
    for op in sorted(ops, key=lambda o: ORDER[o[0]]):
        k = op[0]
        if k == 'reverb':   out = add_reverb(out, op[1], rng)
        elif k == 'band':   out = band_limit(out, op[1], op[2])
        elif k == 'gain':
            peak = float(np.abs(out).max()) + 1e-9
            out = np.clip(out * 10 ** (op[1] / 20), -op[2] * peak, op[2] * peak).astype(np.float32)
        elif k == 'noise':  out = mix_at_snr(out, colored_noise(len(out), op[1], rng), op[2])
        elif k == 'babble': out = mix_at_snr(out, babble(len(out), pool, rng), op[1])
        elif k == 'codec':  out = codec_roundtrip(out, op[1], op[2])
    return np.nan_to_num(out).astype(np.float32)

def degrade(X, ops_list, pool, seed0=0):
    with ThreadPoolExecutor(max_workers=4) as ex:
        return np.stack(list(ex.map(apply_ops, [(X[i], ops_list[i], seed0 + i, pool) for i in range(len(X))])))

def random_ops(rng):
    """Random chain of 1-3 real-world degradations (training augmentation). Brown noise and Vorbis are NEVER used here."""
    k = int(rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
    ops = []
    for kind in rng.choice(['noise', 'babble', 'reverb', 'band', 'gain', 'codec'], size=k, replace=False):
        kind = str(kind)
        if kind == 'noise':    ops.append(('noise', str(rng.choice(['white', 'pink'])), float(rng.uniform(5, 30))))
        elif kind == 'babble': ops.append(('babble', float(rng.uniform(5, 25))))
        elif kind == 'reverb': ops.append(('reverb', float(rng.uniform(0.2, 0.9))))
        elif kind == 'band':   ops.append(('band', float(rng.uniform(100, 400)), float(rng.uniform(3000, 7000))))
        elif kind == 'gain':   ops.append(('gain', float(rng.uniform(-12, 9)), float(rng.uniform(0.6, 1.0))))
        else:                  ops.append(('codec', str(rng.choice(['mp3', 'aac', 'opus'])), int(rng.choice([16, 24, 32, 48, 64]))))
    return ops

def time_mask(X, p, rng):
    X = X.copy()
    for i in range(len(X)):
        if rng.random() < p:
            m = int(rng.integers(1, int(0.1 * MAX_LEN) + 1)); s = int(rng.integers(0, MAX_LEN - m + 1))
            X[i, s:s + m] = 0.0
    return X

CACHE_VERSION = 'v4'      # if you ever change the data/splits, delete the cache folder
CACHE_DIR = '/content/drive/MyDrive/emb_cache' if os.path.isdir('/content/drive/MyDrive') else '/content/emb_cache'
os.makedirs(CACHE_DIR, exist_ok=True)

def embed_set(n, get_window, ops_fn=None, pool=None, mask_p=0.0, bs=64, seed=0, desc=''):
    """Load windows -> (optional) degrade -> (optional) time-mask -> embed.
    Faster: the CPU prepares chunk k+1 in a background thread while the GPU embeds chunk k.
    Resumable: every finished set is saved to CACHE_DIR and re-loaded instead of recomputed."""
    path = os.path.join(CACHE_DIR, re.sub(r'[^A-Za-z0-9_.+-]', '_', f"{CACHE_VERSION}_{desc}_n{n}_s{seed}_m{mask_p}_L{MAX_LEN}") + '.npy')
    if os.path.exists(path):
        print(f"  ↺ {desc}: loaded from cache"); return np.load(path)
    rng = np.random.default_rng(seed)

    def prepare(i):
        X = np.stack([get_window(j) for j in range(i, min(i + bs, n))]).astype(np.float32)
        if ops_fn is not None:
            X = degrade(X, [ops_fn(rng) for _ in range(len(X))], pool, seed0=seed * 1000003 + i)
        if mask_p > 0:
            X = time_mask(X, mask_p, rng)
        return X

    out, t_start = [], time.time()
    with ThreadPoolExecutor(max_workers=1) as prep:          # ONE worker keeps the random draws in a fixed order
        fut = prep.submit(prepare, 0) if n > 0 else None
        for i in range(0, n, bs):
            X = fut.result()
            fut = prep.submit(prepare, i + bs) if i + bs < n else None
            out.append(embed_arrays(X))
            if (i // bs) % 10 == 9:
                done = min(i + bs, n)
                print(f"    {desc}: {done}/{n} ({done / (time.time() - t_start):.1f} clips/s)")
    F = np.concatenate(out); np.save(path, F)
    print(f"  ✓ {desc}: {n} clips in {(time.time() - t_start) / 60:.1f} min")
    return F

def const(ops):
    return lambda r, o=ops: o

def orig_loader(files, random_crop):
    rng = np.random.default_rng(SEED) if random_crop else None
    return lambda j: fix_length(load_wave(files[j][0]), rng)

def wav_loader(df, random_crop):
    rng = np.random.default_rng(SEED) if random_crop else None
    paths = df['path'].tolist()
    return lambda j: wav_window(paths[j], rng)

def make_pool(files, n, seed):
    rng = np.random.default_rng(seed)
    real = [p for p, l in files if l == 0]
    pick = rng.choice(len(real), size=min(n, len(real)), replace=False)
    return np.stack([fix_length(load_wave(real[i]), rng) for i in pick]).astype(np.float32)

POOL_TRAIN = make_pool(train_files, 200, 1)     # background speech for training/validation (real clips only)
POOL_OTHER = make_pool(val_files, 100, 2)       # a DIFFERENT pool for testing
t0 = time.time()

# Containers are re-used if this cell is run again (resume): finished sets are skipped.
train_blocks = globals().get('train_blocks', {'orig': [], 'extra': []})
F_val, Y_val = globals().get('F_val', {}), globals().get('Y_val', {})
F_test, Y_test = globals().get('F_test', {}), globals().get('Y_test', {})

# ---------------- TRAINING features ----------------
y_o_tr = np.array([l for _, l in train_files]); y_e_tr = extra_train['label'].values
print("Embedding TRAIN sets...")
if len(train_blocks['orig']) < 1:
    train_blocks['orig'].append((embed_set(len(train_files), orig_loader(train_files, True), None, None, 0.5, seed=1, desc='orig train (clean)'), y_o_tr))
for a in range(N_AUG_ORIG):
    if len(train_blocks['orig']) < 2 + a:
        train_blocks['orig'].append((embed_set(len(train_files), orig_loader(train_files, True), random_ops, POOL_TRAIN, 0.5,
                                               seed=10 + a, desc=f'orig train (augmented #{a+1})'), y_o_tr))
if len(train_blocks['extra']) < 1:
    train_blocks['extra'].append((embed_set(len(extra_train), wav_loader(extra_train, True), None, None, 0.5, seed=3, desc='extra train (as-is)'), y_e_tr))
for a in range(N_AUG_EXTRA):
    if len(train_blocks['extra']) < 2 + a:
        train_blocks['extra'].append((embed_set(len(extra_train), wav_loader(extra_train, True), random_ops, POOL_TRAIN, 0.5,
                                                seed=20 + a, desc=f'extra train (augmented #{a+1})'), y_e_tr))

# ---------------- VALIDATION conditions (used to pick the threshold) ----------------
VAL_CONDITIONS = {
    'clean':             [],
    'white_noise_15dB':  [('noise', 'white', 15)],
    'babble_10dB':       [('babble', 10)],
    'reverb_rt60_0.5':   [('reverb', 0.5)],
    'mp3_32k+noise_20dB': [('noise', 'white', 20), ('codec', 'mp3', 32)],
}
y_o_va = np.array([l for _, l in val_files])
print("Embedding VALIDATION conditions...")
for i, (name, ops) in enumerate(VAL_CONDITIONS.items()):
    if name not in F_val:
        F_val[name] = embed_set(len(val_files), orig_loader(val_files, False), const(ops) if ops else None, POOL_TRAIN, 0.0, seed=30 + i, desc='val | ' + name)
        Y_val[name] = y_o_va
if 'extra_val (real codecs)' not in F_val:
    F_val['extra_val (real codecs)'] = embed_set(len(extra_val), wav_loader(extra_val, False), None, None, 0.0, seed=40, desc='extra val')
    Y_val['extra_val (real codecs)'] = extra_val['label'].values

# ---------------- TEST conditions (never used for any decision) ----------------
TEST_CONDITIONS = {
    'clean':                          [],
    'white_noise_20dB':               [('noise', 'white', 20)],
    'white_noise_10dB':               [('noise', 'white', 10)],
    'pink_noise_10dB':                [('noise', 'pink', 10)],
    'brown_noise_10dB (unseen type)': [('noise', 'brown', 10)],
    'babble_10dB (other speakers)':   [('babble', 10)],
    'reverb_rt60_0.6':                [('reverb', 0.6)],
    'phone_band_300-3400Hz':          [('band', 300, 3400)],
    'loud_clipped_+9dB':              [('gain', 9, 0.9)],
    'mp3_64k':                        [('codec', 'mp3', 64)],
    'aac_32k':                        [('codec', 'aac', 32)],
    'opus_16k':                       [('codec', 'opus', 16)],
    'vorbis_32k (unseen codec)':      [('codec', 'vorbis', 32)],
    'chain: whatsapp-like (noise 20dB + opus 16k)': [('noise', 'white', 20), ('codec', 'opus', 16)],
    'chain: noisy room (reverb + babble 15dB + mp3 32k)': [('reverb', 0.4), ('babble', 15), ('codec', 'mp3', 32)],
}
y_te = np.array([l for _, l in test_files])
print("Embedding OFFICIAL TEST conditions...")
for i, (name, ops) in enumerate(TEST_CONDITIONS.items()):
    if name in F_test:
        continue
    try:
        F_test[name] = embed_set(len(test_files), orig_loader(test_files, False), const(ops) if ops else None, POOL_OTHER, 0.0,
                                 seed=50 + i, desc='official test | ' + name)
        Y_test[name] = y_te
    except Exception as ex:
        print(f"  skipped {name}: {ex}")

print("Embedding HELD-OUT IDENTITIES...")
for codec in sorted(extra_held['codec'].unique()):
    sub = extra_held[extra_held['codec'] == codec].reset_index(drop=True)
    if sub['label'].nunique() < 2:
        continue
    name = 'heldout_ids | ' + ('clean' if codec == 'none' else codec + (' (unseen codec)' if codec == HOLDOUT_CODEC else ''))
    if name not in F_test:
        F_test[name] = embed_set(len(sub), wav_loader(sub, False), None, None, 0.0, seed=80, desc=name); Y_test[name] = sub['label'].values
clean_held = extra_held[extra_held['codec'] == 'none'].reset_index(drop=True)
if len(clean_held) and clean_held['label'].nunique() == 2:
    for j, (nm, ops) in enumerate([('white_noise_10dB', [('noise', 'white', 10)]), ('babble_10dB', [('babble', 10)]), ('reverb_rt60_0.6', [('reverb', 0.6)])]):
        name = f'heldout_ids | clean + {nm}'
        if name not in F_test:
            F_test[name] = embed_set(len(clean_held), wav_loader(clean_held, False), const(ops), POOL_OTHER, 0.0, seed=90 + j, desc=name)
            Y_test[name] = clean_held['label'].values
print(f"✅ All embeddings ready ({(time.time()-t0)/60:.1f} min this run). Cached in {CACHE_DIR}")


# %% CELL 6 — Train with/without the extra data (3 seeds each) and pick by WORST-CASE validation score
import copy
from sklearn.metrics import roc_auc_score

def new_head():                           # SAME head as v1/v2/v3 so the backend keeps working
    return nn.Sequential(
        nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 1)
    ).to(device)

def head_probs(h, F):
    h.eval()
    with torch.no_grad():
        return torch.sigmoid(h(torch.from_numpy(np.asarray(F, dtype=np.float32)).to(device)).squeeze(1)).cpu().numpy()

def bal_stats(y, p, t):
    y = np.asarray(y).astype(int); pred = p >= t
    return pred[y == 1].mean(), pred[y == 0].mean()          # (recall, false-positive rate)

def robust_threshold(P, Y, grid=np.arange(0.05, 0.96, 0.01)):
    """Threshold that maximises the WORST-case balanced accuracy over all conditions (centre of the best plateau)."""
    worst = []
    for t in grid:
        w = []
        for c in P:
            tpr, fpr = bal_stats(Y[c], P[c], t); w.append((tpr + 1 - fpr) / 2)
        worst.append(min(w))
    worst = np.array(worst); ts = grid[worst >= worst.max() - 0.002]
    return round(float(np.median(ts)), 2), float(worst.max())

F_val_pool = np.concatenate([F_val[c] for c in F_val]).astype(np.float32)
y_val_pool = np.concatenate([np.asarray(Y_val[c]).astype(int) for c in F_val])

def build_train(use_extra):
    blocks = train_blocks['orig'] + (train_blocks['extra'] if use_extra else [])
    return (np.concatenate([F for F, _ in blocks]).astype(np.float32),
            np.concatenate([y for _, y in blocks]).astype(np.float32))

def train_head(F_tr, y_tr, seed, epochs=40, patience=6, batch=128):
    torch.manual_seed(seed); np.random.seed(seed)
    h = new_head()
    Xtr = torch.from_numpy(F_tr).to(device); ytr = torch.from_numpy(y_tr).to(device)
    pw = torch.tensor([float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw); opt = torch.optim.Adam(h.parameters(), lr=1e-3)
    best_auc, best_state, bad = -1.0, None, 0
    for epoch in range(epochs):
        h.train(); perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm) - batch + 1, batch):
            idx = perm[i:i + batch]
            loss = crit(h(Xtr[idx]).squeeze(1), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        auc = roc_auc_score(y_val_pool, head_probs(h, F_val_pool))
        if auc > best_auc:
            best_auc, best_state, bad = auc, copy.deepcopy(h.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    h.load_state_dict(best_state)
    return h

def eval_conditions(h, F_dict, Y_dict, t):
    rows = {}
    for c, F in F_dict.items():
        tpr, fpr = bal_stats(Y_dict[c], head_probs(h, F), t)
        rows[c] = dict(bal_acc=(tpr + 1 - fpr) / 2, recall=tpr, fpr=fpr)
    return pd.DataFrame(rows).T

CONFIGS = {'original data only': False, 'original + extra data': True}
SEEDS = [0, 1, 2]
runs = {}
for cname, use_extra in CONFIGS.items():
    F_tr, y_tr = build_train(use_extra)
    print(f"\n=== {cname}: {len(y_tr)} training examples ===")
    for s in SEEDS:
        h = train_head(F_tr, y_tr, s)
        Pv = {c: head_probs(h, F_val[c]) for c in F_val}
        t, worst_val = robust_threshold(Pv, Y_val)
        tst = eval_conditions(h, F_test, Y_test, t)
        runs[(cname, s)] = dict(head=h, t=t, val_worst=worst_val, tst=tst)
        print(f"  seed {s}: val worst-case bal.acc {worst_val:.4f} | threshold {t:.2f} | "
              f"TEST worst-case bal.acc {tst['bal_acc'].min():.4f} | TEST worst FPR {tst['fpr'].max():.4f}")

pm = lambda x: f"{np.mean(x):.4f} ± {np.std(x):.4f}"
summary = pd.DataFrame({cname: {
    'val worst-case bal.acc':   pm([runs[(cname, s)]['val_worst'] for s in SEEDS]),
    'TEST mean bal.acc':        pm([runs[(cname, s)]['tst']['bal_acc'].mean() for s in SEEDS]),
    'TEST worst-case bal.acc':  pm([runs[(cname, s)]['tst']['bal_acc'].min() for s in SEEDS]),
    'TEST worst false-pos rate': pm([runs[(cname, s)]['tst']['fpr'].max() for s in SEEDS]),
} for cname in CONFIGS})
print("\n=== Does the extra data help ROBUSTNESS? (mean ± std over 3 seeds) ===")
print(summary)

# Choose by VALIDATION only (never by test): best config, then best seed
best_cfg = max(CONFIGS, key=lambda c: np.mean([runs[(c, s)]['val_worst'] for s in SEEDS]))
best_seed = max(SEEDS, key=lambda s: runs[(best_cfg, s)]['val_worst'])
final_head = runs[(best_cfg, best_seed)]['head']
print(f"\n✅ Selected on validation: '{best_cfg}', seed {best_seed}")


# %% CELL 7 — Two thresholds (Suspicious / Likely Fake) + full real-world evaluation
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

def fpr_threshold(p_real, target):
    """Smallest threshold such that at most `target` of REAL clips score above it."""
    s = np.sort(p_real)[::-1]
    return float(s[min(int(target * len(s)), len(s) - 1)]) + 1e-6

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half

Pv = {c: head_probs(final_head, F_val[c]) for c in F_val}
T_SUSP, worst_val = robust_threshold(Pv, Y_val)
real_all = np.concatenate([Pv[c][np.asarray(Y_val[c]).astype(int) == 0] for c in Pv])
T_FAKE = float(min(max(round(fpr_threshold(real_all, 0.01), 2), T_SUSP + 0.02), 0.99))
print(f"🎯 Thresholds (chosen on validation only): Suspicious >= {T_SUSP:.2f} | Likely Fake >= {T_FAKE:.2f}")
print(f"   Likely Fake threshold keeps false flags on REAL validation clips (all conditions pooled) at about 1%.\n")

test_probs = {c: head_probs(final_head, F) for c, F in F_test.items()}
rows = []
for c, p in test_probs.items():
    y = np.asarray(Y_test[c]).astype(int)
    flagged, fakeflag = p >= T_SUSP, p >= T_FAKE
    nr, nf = int((y == 0).sum()), int((y == 1).sum())
    fp, tp = int(flagged[y == 0].sum()), int(flagged[y == 1].sum())
    rows.append({'condition': c, 'n': len(y), 'balanced_acc': (tp / nf + 1 - fp / nr) / 2,
                 'recall': tp / nf, 'recall_95_low': wilson(tp, nf)[0],
                 'false_pos': fp / nr, 'false_pos_95_high': wilson(fp, nr)[1],
                 'false_authentic': 1 - tp / nf, 'real_called_Fake': fakeflag[y == 0].mean(),
                 'fake_called_Fake': fakeflag[y == 1].mean(), 'roc_auc': roc_auc_score(y, p)})
results = pd.DataFrame(rows).set_index('condition')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
off = ~results.index.str.startswith('heldout')
print("=== A) OFFICIAL TEST SET under real-world degradations ===")
print(results[off].round(3))
print("\n=== B) HELD-OUT SPEAKER IDENTITIES ===")
print(results[~off].round(3))
results.round(4).to_csv('robustness_results_v4.csv')

print("\n=== Worst cases (what to expect when conditions are bad) ===")
print("lowest balanced accuracy:", results['balanced_acc'].idxmin(), round(results['balanced_acc'].min(), 3))
print("highest false-positive rate:", results['false_pos'].idxmax(), round(results['false_pos'].max(), 3),
      f"(95% upper bound {results.loc[results['false_pos'].idxmax(), 'false_pos_95_high']:.3f})")
print("highest false-authentic rate:", results['false_authentic'].idxmax(), round(results['false_authentic'].max(), 3))

print("\n=== How often is a 'Likely Fake' flag RIGHT if fakes are rare? (precision) ===")
for c in dict.fromkeys(['clean', results['balanced_acc'].idxmin(), results['false_pos'].idxmax()]):
    tpr, fpr = results.loc[c, 'fake_called_Fake'], results.loc[c, 'real_called_Fake']
    print(f"{c[:52]:54s}" + " | ".join(f"{pi*100:>3.0f}% fakes: {tpr*pi/(tpr*pi + fpr*(1-pi) + 1e-12):.2f}" for pi in [0.01, 0.05, 0.10, 0.50]))

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
names = list(results.index); yy = np.arange(len(names))
axes[0].barh(yy - 0.2, results['recall'], 0.4, label='Recall (fakes caught)')
axes[0].barh(yy + 0.2, 1 - results['false_pos'], 0.4, label='1 - false-positive rate (reals kept)')
axes[0].set_yticks(yy); axes[0].set_yticklabels([n[:45] for n in names], fontsize=7); axes[0].invert_yaxis()
axes[0].set_xlim(0.5, 1.0); axes[0].legend(); axes[0].set_title(f"Per-condition performance (Suspicious threshold {T_SUSP:.2f})"); axes[0].grid(True, axis='x')
for c, p in test_probs.items():
    f_, t_, _ = roc_curve(np.asarray(Y_test[c]).astype(int), p); axes[1].plot(f_, t_, lw=1, label=c[:30])
axes[1].plot([0, 1], [0, 1], 'k--'); axes[1].set_title("ROC curves"); axes[1].legend(fontsize=6); axes[1].grid(True)
plt.tight_layout(); plt.savefig('audio_results_v4.png', dpi=300, bbox_inches='tight'); plt.show()


# %% CELL 8 — FIX for the thresholds: harsher validation + 3-head ensemble + error-target thresholds
# Why: cell 7 picked thresholds on MILD validation noise (0.27 / 0.29, almost no 'Suspicious' band) although
# the test showed real clips in heavy noise get high scores. Here the thresholds are set from explicit error targets
# on a validation set that includes heavy noise, babble and reverb (different clips/parameters than the test conditions).
ENSEMBLE = [runs[(best_cfg, s)]['head'] for s in SEEDS]          # the 3 trained heads of the selected configuration

def ens_probs(F):
    return np.mean([head_probs(h, F) for h in ENSEMBLE], axis=0)

HARD_VAL = {
    'white_noise_12dB':        [('noise', 'white', 12)],
    'white_noise_8dB':         [('noise', 'white', 8)],
    'pink_noise_8dB':          [('noise', 'pink', 8)],
    'babble_8dB':              [('babble', 8)],
    'babble_5dB':              [('babble', 5)],
    'reverb_rt60_0.8':         [('reverb', 0.8)],
    'chain: room+babble+mp3':  [('reverb', 0.5), ('babble', 12), ('codec', 'mp3', 32)],
    'chain: noise+opus':       [('noise', 'white', 12), ('codec', 'opus', 16)],
}
F_val_all, Y_val_all = dict(F_val), dict(Y_val)
print("Embedding HARDER validation conditions (about 1-3 minutes)...")
for i, (name, ops) in enumerate(HARD_VAL.items()):
    F_val_all['hard | ' + name] = embed_set(len(val_files), orig_loader(val_files, False), const(ops), POOL_TRAIN, 0.0,
                                            seed=200 + i, desc='hard val | ' + name)
    Y_val_all['hard | ' + name] = y_o_va

def recall_threshold(p_fake, target):
    """Largest threshold that still flags at least `target` of the FAKE clips."""
    s = np.sort(p_fake)
    return float(s[int((1 - target) * len(s))])

def verdict_rates(y, p, t_s, t_f):
    y = np.asarray(y).astype(int); r, f = p[y == 0], p[y == 1]
    def split(x):
        return (x < t_s).mean(), ((x >= t_s) & (x < t_f)).mean(), (x >= t_f).mean()
    ra, rs, rf = split(r); fa, fs, ff = split(f)
    return dict(real_auth=ra, real_susp=rs, real_fake=rf, fake_auth=fa, fake_susp=fs, fake_fake=ff,
                n_real=len(r), n_fake=len(f))

Pv_all = {c: ens_probs(F) for c, F in F_val_all.items()}
real_all = np.concatenate([Pv_all[c][np.asarray(Y_val_all[c]).astype(int) == 0] for c in Pv_all])
fake_all = np.concatenate([Pv_all[c][np.asarray(Y_val_all[c]).astype(int) == 1] for c in Pv_all])

T_FAKE = min(round(fpr_threshold(real_all, 0.01), 3), 0.995)     # 'Likely Fake': at most ~1% of REAL clips
T_SUSP = round(recall_threshold(fake_all, 0.97), 3)              # 'Suspicious' and up: catches >= 97% of FAKE clips
if T_SUSP > T_FAKE - 0.02:
    print("⚠️ The two targets overlap; the Suspicious band is very narrow.")
    T_SUSP = max(0.01, round(T_FAKE - 0.02, 3))
print(f"\n🎯 Thresholds (validation only): Suspicious >= {T_SUSP} | Likely Fake >= {T_FAKE}")
print(f"   Pooled validation: real clips called Likely Fake {np.mean(real_all >= T_FAKE):.3f} | "
      f"fake clips called Likely Authentic {np.mean(fake_all < T_SUSP):.3f} | "
      f"real clips called Suspicious {np.mean((real_all >= T_SUSP) & (real_all < T_FAKE)):.3f}\n")

test_probs = {c: ens_probs(F) for c, F in F_test.items()}
rows = []
for c, p in test_probs.items():
    r = verdict_rates(Y_test[c], p, T_SUSP, T_FAKE)
    k_rf, k_fa = int(round(r['real_fake'] * r['n_real'])), int(round(r['fake_auth'] * r['n_fake']))
    rows.append({'condition': c, 'n': r['n_real'] + r['n_fake'], **{k: v for k, v in r.items() if not k.startswith('n_')},
                 'real_fake_95_high': wilson(k_rf, r['n_real'])[1], 'fake_auth_95_high': wilson(k_fa, r['n_fake'])[1],
                 'roc_auc': roc_auc_score(np.asarray(Y_test[c]).astype(int), p)})
results = pd.DataFrame(rows).set_index('condition')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
off = ~results.index.str.startswith('heldout')
print("=== A) OFFICIAL TEST SET: what verdict does each kind of clip get? ===")
print(results[off].round(3))
print("\n=== B) HELD-OUT SPEAKER IDENTITIES ===")
print(results[~off].round(3))
results.round(4).to_csv('robustness_results_v4b.csv')

w1 = results['real_fake'].idxmax(); w2 = results['fake_auth'].idxmax()
print("\n=== Worst cases ===")
print(f"Real clip wrongly called LIKELY FAKE: worst {results.loc[w1, 'real_fake']:.3f} in '{w1}' (95% upper bound {results.loc[w1, 'real_fake_95_high']:.3f})")
print(f"Fake clip wrongly called LIKELY AUTHENTIC: worst {results.loc[w2, 'fake_auth']:.3f} in '{w2}' (95% upper bound {results.loc[w2, 'fake_auth_95_high']:.3f})")
print(f"Median over conditions: real->Fake {results['real_fake'].median():.3f} | fake->Authentic {results['fake_auth'].median():.3f}")

print("\n=== How often is a 'Likely Fake' flag RIGHT if fakes are rare? (precision) ===")
for c in dict.fromkeys(['clean', w1, w2]):
    tpr, fpr = results.loc[c, 'fake_fake'], results.loc[c, 'real_fake']
    print(f"{c[:52]:54s}" + " | ".join(f"{pi*100:>3.0f}% fakes: {tpr*pi/(tpr*pi + fpr*(1-pi) + 1e-12):.2f}" for pi in [0.01, 0.05, 0.10, 0.50]))

fig, axes = plt.subplots(1, 2, figsize=(20, 9), sharey=True)
names = list(results.index); yy = np.arange(len(names))
for ax, prefix, title in [(axes[0], 'real', 'REAL clips: verdict given'), (axes[1], 'fake', 'FAKE clips: verdict given')]:
    a, s, f = results[f'{prefix}_auth'].values, results[f'{prefix}_susp'].values, results[f'{prefix}_fake'].values
    ax.barh(yy, a, color='tab:green', label='Likely Authentic'); ax.barh(yy, s, left=a, color='gold', label='Suspicious')
    ax.barh(yy, f, left=a + s, color='tab:red', label='Likely Fake'); ax.set_title(title); ax.set_xlim(0, 1)
axes[0].set_yticks(yy); axes[0].set_yticklabels([n[:48] for n in names], fontsize=7); axes[0].invert_yaxis(); axes[0].legend(loc='lower left', fontsize=8)
plt.tight_layout(); plt.savefig('audio_results_v4b.png', dpi=300, bbox_inches='tight'); plt.show()


# %% CELL 9 — Results at FIXED thresholds from the report (Suspicious >= 0.5, Likely Fake >= 0.7). Nothing is tuned here.
# Uses final_head (cell 6) and F_test / Y_test (cell 5). Set USE_ENSEMBLE = True to evaluate the 3-head average from cell 8.
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

T_S, T_F = 0.5, 0.7
USE_ENSEMBLE = False        # False = the single selected head (same model cell 7 evaluated); True = average of the 3 heads

def get_probs(F):
    if USE_ENSEMBLE:
        return np.mean([head_probs(runs[(best_cfg, s)]['head'], F) for s in SEEDS], axis=0)
    return head_probs(final_head, F)

def wilson_hi(k, n, z=1.96):
    if n == 0:
        return np.nan
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    return c + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den

rows = []
for c, F in F_test.items():
    y = np.asarray(Y_test[c]).astype(int); p = get_probs(F)
    r, f = p[y == 0], p[y == 1]                      # scores of REAL and FAKE clips
    row = {'condition': c, 'n': len(y), 'roc_auc': roc_auc_score(y, p)}
    for t in (T_S, T_F):                             # simple binary decision at each fixed threshold
        tp, fp = int((f >= t).sum()), int((r >= t).sum())
        row[f'acc@{t}'] = (tp + len(r) - fp) / len(y)
        row[f'recall@{t}'] = tp / len(f)
        row[f'FPR@{t}'] = fp / len(r)
    # three-way verdict exactly as in the report (FR4 / Algorithm 2)
    row['real->Fake'] = (r >= T_F).mean();  row['real->Susp'] = ((r >= T_S) & (r < T_F)).mean()
    row['fake->Authentic'] = (f < T_S).mean(); row['fake->Fake'] = (f >= T_F).mean()
    row['real->Fake_95hi'] = wilson_hi(int((r >= T_F).sum()), len(r))
    row['fake->Auth_95hi'] = wilson_hi(int((f < T_S).sum()), len(f))
    rows.append(row)

res = pd.DataFrame(rows).set_index('condition')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
off = ~res.index.str.startswith('heldout')
print(f"FIXED thresholds: Suspicious >= {T_S} | Likely Fake >= {T_F}  | model: {'ensemble of 3 heads' if USE_ENSEMBLE else 'single selected head'}\n")
print("=== A) OFFICIAL TEST SET ===");  print(res[off].round(3))
print("\n=== B) HELD-OUT SPEAKER IDENTITIES ==="); print(res[~off].round(3))
print("\n=== Summary ===")
for t in (T_S, T_F):
    print(f"threshold {t}: mean accuracy {res[f'acc@{t}'].mean():.4f} | worst accuracy {res[f'acc@{t}'].min():.4f} "
          f"('{res[f'acc@{t}'].idxmin()}') | worst FPR {res[f'FPR@{t}'].max():.4f} ('{res[f'FPR@{t}'].idxmax()}')")
print(f"worst real->Likely Fake: {res['real->Fake'].max():.4f} ('{res['real->Fake'].idxmax()}') | "
      f"worst fake->Likely Authentic: {res['fake->Authentic'].max():.4f} ('{res['fake->Authentic'].idxmax()}')")
res.round(4).to_csv('results_fixed_thresholds.csv')
print("\nSaved: results_fixed_thresholds.csv")


# %% CELL 10 (OPTIONAL) — Test on YOUR OWN clips (e.g. Arabic speech, WhatsApp recordings)
# Put files in:  EXTERNAL_DIR/real/*.(wav|mp3|m4a|ogg|mp4)   and   EXTERNAL_DIR/fake/*.(...)
import librosa
EXTERNAL_DIR = '/content/drive/MyDrive/external_test'

def predict_clip(w):
    """Deployment-style scoring: 4 s windows, score each, average."""
    if len(w) < MAX_LEN:
        w = np.pad(w, (0, MAX_LEN - len(w)), mode='wrap')
    wins = np.stack([w[i:i + MAX_LEN] for i in range(0, len(w) - MAX_LEN + 1, MAX_LEN)]).astype(np.float32)
    return float(ens_probs(embed_arrays(wins)).mean())

def verdict(p):
    return 'Likely Fake' if p >= T_FAKE else ('Suspicious' if p >= T_SUSP else 'Likely Authentic')

if os.path.isdir(EXTERNAL_DIR):
    ext_p, ext_y = [], []
    for cls, label in [('real', 0), ('fake', 1)]:
        for f in sorted(glob.glob(os.path.join(EXTERNAL_DIR, cls, '*'))):
            try:
                w, _ = librosa.load(f, sr=SR, mono=True)
                ext_p.append(predict_clip(w)); ext_y.append(label)
            except Exception as ex:
                print("skipped", os.path.basename(f), ex)
    if ext_p:
        print(pd.crosstab(pd.Series(ext_y).map({0: 'actually real', 1: 'actually fake'}), pd.Series(ext_p).map(verdict)))
else:
    print(f"ℹ️ Skipped: create {EXTERNAL_DIR}/real and /fake to test on your own clips.")


# %% CELL 11 — Export v4 deliverables to Drive
import shutil, os
from google.colab import drive
drive.mount('/content/drive')

HEAD_FILES = []
for i_, h_ in enumerate(ENSEMBLE):
    HEAD_FILES.append(f'robust_audio_classifier_head_v4_seed{i_}.pth'); torch.save(h_.state_dict(), HEAD_FILES[-1])
export_dir = '/content/drive/MyDrive/audio_deliverables_v4'
os.makedirs(export_dir, exist_ok=True)
for f in HEAD_FILES + ['robustness_results_v4.csv', 'robustness_results_v4b.csv', 'audio_results_v4.png', 'audio_results_v4b.png', 'results_fixed_thresholds.csv']:
    if os.path.exists(f):
        shutil.copy(f, export_dir)

readme_lines = [
    "# Audio Deepfake Detector v4 (robustness-focused) - Handoff to Member 4 (Backend)",
    "",
    "## Files",
    "- robust_audio_classifier_head_v4_seed0/1/2.pth : THREE trained heads (state_dicts), same architecture as v1-v3. Score = mean of the three sigmoid outputs",
    f"- Thresholds (validation: Likely Fake keeps ~1% of real clips; Suspicious catches >=97% of fake clips): Suspicious >= {T_SUSP}, Likely Fake >= {T_FAKE}",
    "",
    "## Model (must match exactly)",
    "- Backbone: Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base'), all params frozen",
    "- Head: Linear(768,256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.3) -> Linear(256,64) -> ReLU -> Dropout(0.3) -> Linear(64,1)",
    "- for each of the 3 files: head_i.load_state_dict(torch.load(file)); head_i.eval()  (the backbone is shared, only the 3 small heads differ)",
    "",
    "## Preprocessing",
    "- Extract audio from the video, convert to MONO 16 kHz float waveform",
    "- Split into non-overlapping 4-second windows (64000 samples); if shorter, TILE it (np.pad mode='wrap'), do not zero-pad",
    "- Wav2Vec2FeatureExtractor(sampling_rate=16000, padding=True) -> backbone -> mean over time -> head -> sigmoid",
    "- Final audio score = mean of the window scores",
    "",
    "## Decision logic (replaces the fixed 0.5 / 0.7 thresholds)",
    f"- score >= {T_FAKE} = Likely Fake",
    f"- {T_SUSP} <= score < {T_FAKE} = Suspicious",
    f"- score < {T_SUSP} = Likely Authentic",
    "",
    "## Training",
    f"- Selected configuration: {best_cfg} (seed {best_seed}), chosen on validation worst-case balanced accuracy",
    "- Augmentation: white/pink noise, babble, reverb, band-limiting, gain/clipping, MP3/AAC/Opus (Vorbis and brown noise held out for testing)",
    "",
    "## Known limitations",
    "- Training data is FakeAVCeleb-derived: unseen voice-cloning systems and Arabic speech are NOT validated",
]
with open(os.path.join(export_dir, 'README_Member4_v4.md'), 'w') as f:
    f.write("\n".join(readme_lines))
print("✅ Deliverables saved to:", export_dir)
print(f"🎉 DONE. Thresholds -> Suspicious {T_SUSP} | Likely Fake {T_FAKE}")
