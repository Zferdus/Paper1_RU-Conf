# ============================================================
# PAPER 1 — SMOOTH CORRECTED GOOGLE COLAB PIPELINE (ONE CELL)
#
# From the beginning:
#   1) Mount Drive
#   2) Install/check dependencies and Ollama
#   3) Pull four models
#   4) Download six KG-FM ZIP archives
#   5) Read records directly from ZIP files
#   6) Build/reuse the corrected 40 MOF + 40 COF + 40 HOF set
#   7) Apply all known repairs/replacements and central-topic audits
#   8) Freeze/hash the final dataset
#   9) Run naive vs engineered zero-shot extraction (960 runs)
#  10) Light primary cleaning (garbage/duplicate removal only)
#  11) Primary semantic agreement + secondary evidence audit
#  12) Bootstrap CIs, Wilcoxon + Holm, figures, environment, ZIP bundle
#
# IMPORTANT MANUSCRIPT WORDING:
# - The reference is Qwen2-72B-derived, not independent ground truth.
# - Scores measure agreement with that pseudo-reference.
# - Ollama JSON schema is constrained structured decoding; JSON validity
#   is not spontaneous/unconstrained JSON-following capability.
# - Primary scores use lightly cleaned schema-valid triples.
# - Evidence-valid triples are a secondary conservative audit,
#   not the primary model-performance score or human-verified truth.
# ============================================================

# -----------------------------
# 0. MOUNT GOOGLE DRIVE
# -----------------------------
from google.colab import drive

drive.mount('/content/drive')

# -----------------------------
# 1. STANDARD IMPORTS / PATHS
# -----------------------------
import os
import sys
import re
import io
import json
import time
import html
import math
import random
import shutil
import zipfile
import hashlib
import platform
import subprocess
import importlib
from pathlib import Path
from collections import Counter, defaultdict

DRIVE_PROJECT = Path('/content/drive/MyDrive/Paper1_KG_Colab_NewRun')
DATA_DIR = DRIVE_PROJECT / 'kgfm_data'
ARCHIVE_DIR = DATA_DIR / 'source_archives'
RESULT_DIR = DRIVE_PROJECT / 'results_smooth_corrected'
ENV_DIR = RESULT_DIR / 'environment'

for directory in [DRIVE_PROJECT, DATA_DIR, ARCHIVE_DIR, RESULT_DIR, ENV_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

print('Drive project:', DRIVE_PROJECT)
print('Data directory:', DATA_DIR)
print('Result directory:', RESULT_DIR)

# -----------------------------
# 2. INSTALL ONLY REQUIRED EXTRAS
#    Do not upgrade Colab core NumPy/Pandas/SciPy.
# -----------------------------
def run_command(command, check=True, capture=False, env=None):
    print('$', ' '.join(map(str, command)))
    return subprocess.run(
        list(map(str, command)),
        check=check,
        text=True,
        capture_output=capture,
        env=env,
    )

# Ollama's Linux package currently needs these utilities in Colab.
run_command(['apt-get', 'update', '-qq'])
run_command(['apt-get', 'install', '-y', '-qq', 'curl', 'zstd', 'pciutils'])

MODULE_TO_PACKAGE = {
    'requests': 'requests>=2.31,<3',
    'pandas': 'pandas>=2,<3',
    'numpy': 'numpy>=1.26,<3',
    'scipy': 'scipy>=1.11,<2',
    'sklearn': 'scikit-learn>=1.3,<2',
    'matplotlib': 'matplotlib>=3.7,<4',
    'openpyxl': 'openpyxl>=3.1,<4',
    'statsmodels': 'statsmodels>=0.14,<1',
    'psutil': 'psutil>=5.9,<8',
    'sentence_transformers': 'sentence-transformers>=3,<6',
}

missing_packages = []
for module_name, package_spec in MODULE_TO_PACKAGE.items():
    try:
        importlib.import_module(module_name)
    except Exception:
        missing_packages.append(package_spec)

if missing_packages:
    run_command([
        sys.executable, '-m', 'pip', 'install', '-q',
        *missing_packages,
    ])
else:
    print('Required Python packages are already available.')

import requests
import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from sentence_transformers import SentenceTransformer
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from IPython.display import display

print('Python:', sys.version.split()[0])
print('Platform:', platform.platform())
print('RAM GB:', round(psutil.virtual_memory().total / 1024**3, 2))

# Full 960-run inference is intentionally GPU-only. A CPU runtime would take
# many hours and would make runtime comparisons scientifically misleading.
gpu_probe = subprocess.run(
    ['bash', '-lc', 'command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L'],
    text=True,
    capture_output=True,
)
if gpu_probe.returncode != 0 or not gpu_probe.stdout.strip():
    raise RuntimeError(
        'No NVIDIA GPU was detected. In Colab select Runtime -> Change runtime type '
        '-> T4 GPU, reconnect, and rerun this same one-cell notebook.'
    )
print('Detected GPU:')
print(gpu_probe.stdout.strip())
run_command(['bash', '-lc', 'nvidia-smi'], check=False)

# -----------------------------
# 3. INSTALL / START OLLAMA
# -----------------------------
if shutil.which('ollama') is None:
    run_command([
        'bash', '-lc',
        'curl -fsSL https://ollama.com/install.sh | sh',
    ])
else:
    print('Ollama already installed:', shutil.which('ollama'))

# Stop only an existing Ollama server, then start a clean background server.
run_command(['bash', '-lc', "pkill -f 'ollama serve' || true"], check=False)
server_log = Path('/content/ollama_server.log')
with open(server_log, 'w', encoding='utf-8') as log_handle:
    subprocess.Popen(
        ['ollama', 'serve'],
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

OLLAMA_URL = 'http://127.0.0.1:11434'
for _ in range(60):
    try:
        response = requests.get(f'{OLLAMA_URL}/api/tags', timeout=3)
        if response.status_code == 200:
            break
    except requests.RequestException:
        pass
    time.sleep(2)
else:
    log_preview = server_log.read_text(encoding='utf-8', errors='ignore')[-4000:]
    raise RuntimeError('Ollama server did not start.\n' + log_preview)

run_command(['ollama', '--version'])

# -----------------------------
# 4. PULL THE FOUR MODELS
# -----------------------------
MODELS = [
    'gemma3:270m',
    'qwen3:0.6b',
    'smollm2:1.7b',
    'qwen3:1.7b',
]
STYLES = ['naive', 'engineered']

for model_name in MODELS:
    print('\nPulling/checking:', model_name)
    run_command(['ollama', 'pull', model_name])

run_command(['ollama', 'list'])

# -----------------------------
# 5. DOWNLOAD SIX KG-FM ARCHIVES
#    Archives are kept as ZIPs and read directly; no mass extraction.
# -----------------------------
MATERIALS = ['MOF', 'COF', 'HOF']
BASE_URL = 'https://raw.githubusercontent.com/MontageBai/KGFM/main'

ARCHIVE_URLS = {}
for material in MATERIALS:
    ARCHIVE_URLS[(material, 'abstract')] = (
        f'{BASE_URL}/Abstract%20Text/{material}Abstracttext.zip'
    )
    ARCHIVE_URLS[(material, 'reference')] = (
        f'{BASE_URL}/Json%20File/{material}Jsonfile.zip'
    )


def download_file(url, destination, min_size=100):
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size >= min_size:
        try:
            with zipfile.ZipFile(destination) as archive:
                bad_member = archive.testzip()
                if bad_member is None:
                    print('Reusing:', destination.name, destination.stat().st_size, 'bytes')
                    return destination
        except zipfile.BadZipFile:
            pass
        destination.unlink(missing_ok=True)

    temporary = destination.with_suffix(destination.suffix + '.part')
    temporary.unlink(missing_ok=True)
    print('Downloading:', url)
    with requests.get(url, stream=True, timeout=(30, 600)) as response:
        response.raise_for_status()
        with open(temporary, 'wb') as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    if temporary.stat().st_size < min_size:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f'Downloaded file is unexpectedly small: {url}')
    temporary.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f'Corrupt ZIP member {bad_member} in {destination}')
    print('Saved:', destination, destination.stat().st_size, 'bytes')
    return destination


ARCHIVE_PATHS = {}
for (material, kind), url in ARCHIVE_URLS.items():
    filename = f'{material}_{kind}.zip'
    ARCHIVE_PATHS[(material, kind)] = download_file(
        url,
        ARCHIVE_DIR / filename,
    )

# -----------------------------
# 6. ZIP INDEX / RECORD PARSING
# -----------------------------
def build_zip_member_index(zip_path, expected_suffix):
    index = {}
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith('/'):
                continue
            path = Path(member)
            if path.suffix.lower() != expected_suffix.lower():
                continue
            sample_id = path.stem
            # Keep first occurrence; duplicate IDs inside one archive are not allowed.
            if sample_id in index and index[sample_id] != member:
                raise RuntimeError(
                    f'Duplicate sample ID {sample_id} inside {zip_path.name}: '
                    f'{index[sample_id]} and {member}'
                )
            index[sample_id] = member
    if not index:
        raise RuntimeError(f'No {expected_suffix} members found in {zip_path}')
    return index


ABSTRACT_MEMBERS = {
    material: build_zip_member_index(ARCHIVE_PATHS[(material, 'abstract')], '.txt')
    for material in MATERIALS
}
REFERENCE_MEMBERS = {
    material: build_zip_member_index(ARCHIVE_PATHS[(material, 'reference')], '.json')
    for material in MATERIALS
}

COMMON_IDS = {
    material: sorted(
        set(ABSTRACT_MEMBERS[material]) & set(REFERENCE_MEMBERS[material]),
        key=lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value)),
    )
    for material in MATERIALS
}

for material in MATERIALS:
    print(
        material,
        'abstracts=', len(ABSTRACT_MEMBERS[material]),
        'references=', len(REFERENCE_MEMBERS[material]),
        'matched=', len(COMMON_IDS[material]),
    )


# Keep the six ZIP files open for fast direct member access.
ZIP_HANDLES = {
    key: zipfile.ZipFile(path)
    for key, path in ARCHIVE_PATHS.items()
}


def read_zip_text(material, kind, member_name):
    raw_bytes = ZIP_HANDLES[(material, kind)].read(member_name)
    return raw_bytes.decode('utf-8', errors='ignore')


def clean_space(value):
    value = html.unescape(str(value))
    value = re.sub(r'<[^>]+>', ' ', value)
    value = value.replace('\r', '\n')
    value = re.sub(r'[ \t]+', ' ', value)
    value = re.sub(r'\n\s*\n+', '\n', value)
    return value.strip()


def parse_ti_ab_record(raw_text):
    """Return (title, abstract). Reject title-only records."""
    text = html.unescape(str(raw_text)).replace('\r\n', '\n').replace('\r', '\n')
    title_match = re.search(
        r'(?ims)^\s*TI\s+(.*?)(?=^\s*AB\s+|\Z)',
        text,
    )
    abstract_match = re.search(
        r'(?ims)^\s*AB\s+(.*)\Z',
        text,
    )

    if title_match:
        title = re.sub(r'\s+', ' ', title_match.group(1)).strip()
    else:
        nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = nonempty_lines[0] if nonempty_lines else ''
        title = re.sub(r'^\s*TI\s+', '', title, flags=re.IGNORECASE).strip()

    if abstract_match:
        abstract = re.sub(r'\s+', ' ', abstract_match.group(1)).strip()
    else:
        # A genuine AB field is required. This prevents title-only records.
        abstract = ''

    title = re.sub(r'^\s*TI\s+', '', title, flags=re.IGNORECASE).strip()
    abstract = re.sub(r'^\s*AB\s+', '', abstract, flags=re.IGNORECASE).strip()
    return title, abstract


REFERENCE_KEYS = {'start_node', 'relationship', 'end_node'}


def collect_triple_objects(value):
    found = []
    if isinstance(value, list):
        for item in value:
            found.extend(collect_triple_objects(item))
    elif isinstance(value, dict):
        if REFERENCE_KEYS.issubset(value):
            found.append({
                'start_node': str(value['start_node']).strip(),
                'relationship': str(value['relationship']).strip(),
                'end_node': str(value['end_node']).strip(),
            })
        else:
            preferred_keys = [
                'triples', 'knowledge_graph', 'knowledge_graph_triples',
                'data', 'result', 'results', 'output',
            ]
            used_preferred = False
            for key in preferred_keys:
                if key in value:
                    found.extend(collect_triple_objects(value[key]))
                    used_preferred = True
            if not used_preferred:
                for nested_value in value.values():
                    if isinstance(nested_value, (list, dict)):
                        found.extend(collect_triple_objects(nested_value))
    return found


def normalize_reference(reference_object):
    triples = collect_triple_objects(reference_object)
    cleaned = []
    seen = set()
    for triple in triples:
        if not all(isinstance(triple.get(key), str) and triple[key].strip() for key in REFERENCE_KEYS):
            continue
        key = tuple(triple[field].strip().lower() for field in ['start_node', 'relationship', 'end_node'])
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({field: triple[field].strip() for field in ['start_node', 'relationship', 'end_node']})
    return cleaned


RECORD_CACHE = {}


def read_corpus_sample(material, sample_id):
    cache_key = (str(material), str(sample_id))
    if cache_key in RECORD_CACHE:
        return dict(RECORD_CACHE[cache_key])

    sample_id = str(sample_id)
    if sample_id not in ABSTRACT_MEMBERS[material] or sample_id not in REFERENCE_MEMBERS[material]:
        raise KeyError(f'{material} sample {sample_id} is not present in both archives.')

    raw_text = read_zip_text(
        material,
        'abstract',
        ABSTRACT_MEMBERS[material][sample_id],
    )
    title, abstract = parse_ti_ab_record(raw_text)

    raw_reference = read_zip_text(
        material,
        'reference',
        REFERENCE_MEMBERS[material][sample_id],
    )
    try:
        reference_object = json.loads(raw_reference)
    except json.JSONDecodeError as error:
        raise RuntimeError(f'Invalid reference JSON for {material} {sample_id}: {error}')

    sample = {
        'id': sample_id,
        'material': material,
        'title': clean_space(title),
        'text': clean_space(abstract),
        'reference': normalize_reference(reference_object),
    }
    RECORD_CACHE[cache_key] = dict(sample)
    return sample

# -----------------------------
# 7. MATERIAL-CENTRALITY AUDIT
#    Corrected HOF logic: explicit title OR opening abstract is sufficient.
# -----------------------------
def split_sentences(text):
    text = clean_space(text)
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9(\[])', text)
    return [part.strip() for part in parts if part.strip()]


def first_three_sentences(text):
    return ' '.join(split_sentences(text)[:3])


MATERIAL_PATTERNS = {
    'MOF': re.compile(
        r'\b(?:metal\s*[-–—]?\s*organic\s+frameworks?|MOFs?|'
        r'zeolitic\s+imidazolate\s+frameworks?|ZIFs?(?:-\d+)?)\b',
        re.IGNORECASE,
    ),
    'COF': re.compile(
        r'\b(?:covalent\s*[-–—]?\s*organic\s+frameworks?|COFs?)\b',
        re.IGNORECASE,
    ),
    'HOF': re.compile(
        r'\b(?:hydrogen\s*[-–—]?\s*bonded\s+organic\s+frameworks?|HOFs?)\b',
        re.IGNORECASE,
    ),
}

ACRONYM_COLLISION_PATTERNS = {
    'MOF': re.compile(r'\bmeta\s*[- ]?object\s+facility\b', re.IGNORECASE),
    'COF': re.compile(
        r'\b(?:coefficient of friction|friction coefficient|tribolog|wear resistance)\b',
        re.IGNORECASE,
    ),
    'HOF': re.compile(
        r'\b(?:hollow optical fib(?:er|re)|optical fib(?:er|re))\b',
        re.IGNORECASE,
    ),
}


def audit_sample(sample):
    material = str(sample.get('material', '')).upper().strip()
    sample_id = str(sample.get('id', '')).strip()
    title = clean_space(sample.get('title', ''))
    abstract = clean_space(sample.get('text', ''))
    reference = sample.get('reference', [])

    reasons = []
    if material not in MATERIALS:
        reasons.append('invalid_material')
    if not sample_id:
        reasons.append('missing_id')
    if len(re.findall(r'\b\w+\b', abstract)) < 20:
        reasons.append('abstract_missing_or_too_short')
    if re.match(r'^\s*(?:TI|AB)\s+', abstract, flags=re.IGNORECASE):
        reasons.append('dataset_marker_remains')
    if not isinstance(reference, list) or len(reference) == 0:
        reasons.append('empty_or_invalid_reference')

    if material in MATERIAL_PATTERNS:
        opening = first_three_sentences(abstract)
        own_in_title = bool(MATERIAL_PATTERNS[material].search(title))
        own_in_opening = bool(MATERIAL_PATTERNS[material].search(opening))
        other_in_title = [
            other for other in MATERIALS
            if other != material and MATERIAL_PATTERNS[other].search(title)
        ]
        collision = bool(ACRONYM_COLLISION_PATTERNS[material].search(title + ' ' + opening))
        wrong_title_focus = bool(other_in_title) and not own_in_title
        central_topic_pass = (own_in_title or own_in_opening) and not wrong_title_focus and not collision

        if not (own_in_title or own_in_opening):
            reasons.append('material_absent_from_title_and_opening')
        if wrong_title_focus:
            reasons.append('wrong_material_title_focus_' + '_'.join(other_in_title))
        if collision:
            reasons.append('acronym_collision')
    else:
        own_in_title = False
        own_in_opening = False
        other_in_title = []
        wrong_title_focus = False
        collision = False
        central_topic_pass = False

    return {
        'sample_id': sample_id,
        'material': material,
        'title': title,
        'own_material_in_title': own_in_title,
        'own_material_in_first_three_sentences': own_in_opening,
        'other_materials_in_title': ','.join(other_in_title),
        'wrong_material_title_focus': wrong_title_focus,
        'acronym_collision': collision,
        'abstract_word_count': len(re.findall(r'\b\w+\b', abstract)),
        'reference_triple_count': len(reference) if isinstance(reference, list) else -1,
        'central_topic_pass': central_topic_pass,
        'audit_pass': len(reasons) == 0,
        'reasons': ';'.join(sorted(set(reasons))),
    }

# -----------------------------
# 8. BUILD DETERMINISTIC ELIGIBLE RESERVE POOLS
#    Scan only until enough eligible records are found; do not parse
#    the entire 100k+ corpus on every Colab rerun.
# -----------------------------
ELIGIBLE_POOL = {material: [] for material in MATERIALS}
CORPUS_SCAN_AUDIT_ROWS = []
TARGET_ELIGIBLE_POOL = 160

for material in MATERIALS:
    print(f'\nScanning {material} corpus for eligible central-topic records...')
    shuffled_ids = list(COMMON_IDS[material])
    rng = random.Random({'MOF': 4201, 'COF': 4301, 'HOF': 4401}[material])
    rng.shuffle(shuffled_ids)

    for position, sample_id in enumerate(shuffled_ids, start=1):
        try:
            sample = read_corpus_sample(material, sample_id)
            audit = audit_sample(sample)
        except Exception as error:
            audit = {
                'sample_id': str(sample_id),
                'material': material,
                'title': '',
                'audit_pass': False,
                'central_topic_pass': False,
                'reasons': 'read_or_parse_error:' + str(error)[:250],
            }
            sample = None

        audit['scan_position'] = position
        CORPUS_SCAN_AUDIT_ROWS.append(audit)
        if sample is not None and audit.get('audit_pass', False):
            ELIGIBLE_POOL[material].append(sample)

        if len(ELIGIBLE_POOL[material]) >= TARGET_ELIGIBLE_POOL:
            break

    print(
        material,
        'eligible records collected=', len(ELIGIBLE_POOL[material]),
        'records scanned=', position,
    )
    if len(ELIGIBLE_POOL[material]) < 40:
        raise RuntimeError(f'Fewer than 40 eligible {material} records.')

pd.DataFrame(CORPUS_SCAN_AUDIT_ROWS).to_csv(
    DATA_DIR / 'deterministic_corpus_scan_audit.csv',
    index=False,
)

# -----------------------------
# 9. LOAD EXISTING EVALUATION SET OR CREATE A FRESH DETERMINISTIC SET
# -----------------------------
EVALUATION_PATH = DATA_DIR / 'evaluation_samples.json'
MATERIAL_SEEDS = {'MOF': 42, 'COF': 43, 'HOF': 44}
N_PER_MATERIAL = 40


def normalize_existing_sample(raw_sample):
    material = str(raw_sample.get('material', '')).upper().strip()
    sample_id = str(raw_sample.get('id', '')).strip()
    # Read again from the authoritative material archive to remove TI/AB contamination.
    return read_corpus_sample(material, sample_id)


if EVALUATION_PATH.exists():
    print('\nReusing and revalidating existing evaluation_samples.json')
    raw_evaluation = json.loads(EVALUATION_PATH.read_text(encoding='utf-8'))
    if not isinstance(raw_evaluation, list):
        raise RuntimeError('evaluation_samples.json must contain a list.')
    evaluation_samples = []
    for raw_sample in raw_evaluation:
        evaluation_samples.append(normalize_existing_sample(raw_sample))
    selection_mode = 'reused_existing_evaluation_file_then_authoritatively_reloaded'
else:
    print('\nNo evaluation_samples.json found; creating a deterministic corrected set.')
    evaluation_samples = []
    for material in MATERIALS:
        pool = sorted(
            ELIGIBLE_POOL[material],
            key=lambda sample: (
                0, int(sample['id'])
            ) if str(sample['id']).isdigit() else (1, str(sample['id'])),
        )
        rng = random.Random(MATERIAL_SEEDS[material])
        shuffled = pool.copy()
        rng.shuffle(shuffled)
        evaluation_samples.extend(shuffled[:N_PER_MATERIAL])
    selection_mode = 'fresh_deterministic_central_topic_selection'

# -----------------------------
# 10. APPLY EVERY KNOWN REPAIR / REPLACEMENT
# -----------------------------
# These maps reproduce the repairs made during the audit sequence.
KNOWN_REPLACEMENTS = {
    # Missing-AB/title-only repairs
    ('MOF', '58461'): '28391',
    ('COF', '5754'): '2521',
    ('COF', '4638'): '2229',
    ('COF', '4434'): '7566',
    ('COF', '9665'): '7027',
    ('HOF', '344'): '2',

    # Central-topic repairs
    ('MOF', '56728'): '6085',
    ('MOF', '57431'): '33932',
    ('MOF', '62512'): '46737',
    ('MOF', '59356'): '15314',
    ('MOF', '39198'): '13045',
    ('MOF', '31317'): '19082',
    ('COF', '9672'): '8083',
    ('COF', '7566'): '2536',
    ('COF', '9214'): '4761',
    ('COF', '6906'): '4383',
    ('HOF', '345'): '265',
    ('HOF', '8601'): '456',
    ('HOF', '3021'): '27',
    ('HOF', '4017'): '739',

    # Final manual correction: MOF-focused article incorrectly stored in COF corpus
    ('COF', '7027'): '7096',
}

replacement_rows = []

# Apply chained mappings safely (e.g., 9665 -> 7027 -> 7096).
for index, sample in enumerate(list(evaluation_samples)):
    material = sample['material']
    current_id = str(sample['id'])
    visited = set()
    while (material, current_id) in KNOWN_REPLACEMENTS:
        if current_id in visited:
            raise RuntimeError(f'Replacement cycle detected for {material} {current_id}')
        visited.add(current_id)
        new_id = KNOWN_REPLACEMENTS[(material, current_id)]
        old_sample = sample
        sample = read_corpus_sample(material, new_id)
        replacement_rows.append({
            'material': material,
            'removed_sample_id': current_id,
            'removed_title': old_sample.get('title', ''),
            'reason': 'known_repair_or_central_topic_correction',
            'replacement_sample_id': new_id,
            'replacement_title': sample.get('title', ''),
        })
        current_id = new_id
    evaluation_samples[index] = sample

# -----------------------------
# 11. AUTOMATIC FINAL REPAIR FROM UNUSED ELIGIBLE RESERVE
# -----------------------------
def sample_key(sample):
    return sample['material'], str(sample['id'])


def choose_unused_replacement(material, used_keys):
    pool = sorted(
        ELIGIBLE_POOL[material],
        key=lambda sample: (
            0, int(sample['id'])
        ) if str(sample['id']).isdigit() else (1, str(sample['id'])),
    )
    for candidate in pool:
        key = sample_key(candidate)
        if key not in used_keys:
            return candidate
    raise RuntimeError(f'No unused eligible replacement remains for {material}.')

# Remove duplicates within a material and replace invalid/failing records.
used_keys = set()
for index, sample in enumerate(list(evaluation_samples)):
    key = sample_key(sample)
    audit = audit_sample(sample)
    needs_replacement = key in used_keys or not audit['audit_pass']

    if needs_replacement:
        replacement = choose_unused_replacement(sample['material'], used_keys)
        replacement_rows.append({
            'material': sample['material'],
            'removed_sample_id': sample['id'],
            'removed_title': sample.get('title', ''),
            'reason': 'duplicate_or_failed_final_audit:' + audit['reasons'],
            'replacement_sample_id': replacement['id'],
            'replacement_title': replacement.get('title', ''),
        })
        evaluation_samples[index] = replacement
        key = sample_key(replacement)

    used_keys.add(key)

# Enforce exactly 40 per class. Trim excess deterministically or fill shortage.
rebalanced_samples = []
for material in MATERIALS:
    material_samples = [sample for sample in evaluation_samples if sample['material'] == material]
    # Keep order for an existing corrected set.
    material_samples = material_samples[:N_PER_MATERIAL]
    material_used = {sample_key(sample) for sample in rebalanced_samples + material_samples}
    while len(material_samples) < N_PER_MATERIAL:
        replacement = choose_unused_replacement(material, material_used)
        material_samples.append(replacement)
        material_used.add(sample_key(replacement))
        replacement_rows.append({
            'material': material,
            'removed_sample_id': '',
            'removed_title': '',
            'reason': 'filled_material_shortage',
            'replacement_sample_id': replacement['id'],
            'replacement_title': replacement.get('title', ''),
        })
    rebalanced_samples.extend(material_samples)

evaluation_samples = rebalanced_samples

# -----------------------------
# 12. FINAL DATASET AUDIT / FREEZE
# -----------------------------
final_audit_rows = [audit_sample(sample) for sample in evaluation_samples]
final_audit_df = pd.DataFrame(final_audit_rows)
final_audit_df.to_csv(DATA_DIR / 'final_dataset_audit.csv', index=False)
pd.DataFrame(replacement_rows).to_csv(DATA_DIR / 'all_replacements_and_repairs.csv', index=False)

failed_final = final_audit_df[~final_audit_df['audit_pass']]
if len(failed_final):
    display(failed_final)
    raise RuntimeError(f'{len(failed_final)} final samples failed the dataset audit.')

final_distribution = pd.Series([sample['material'] for sample in evaluation_samples]).value_counts()
print('\nFinal distribution:')
print(final_distribution)
for material in MATERIALS:
    if int(final_distribution.get(material, 0)) != N_PER_MATERIAL:
        raise RuntimeError(f'Expected 40 {material}, found {final_distribution.get(material, 0)}')

keys = [sample_key(sample) for sample in evaluation_samples]
if len(keys) != len(set(keys)):
    raise RuntimeError('Duplicate material/sample-ID combinations remain.')

# Final explicit checks from the repair history.
if any(sample['material'] == 'COF' and sample['id'] == '7027' for sample in evaluation_samples):
    raise RuntimeError('Misclassified COF sample 7027 is still present.')
if selection_mode.startswith('reused'):
    # The corrected existing set is expected to contain 7096.
    if not any(sample['material'] == 'COF' and sample['id'] == '7096' for sample in evaluation_samples):
        raise RuntimeError('Corrected COF replacement 7096 is missing from the reused set.')

# Cross-material content leakage audit by exact normalized abstract hash.
abstract_hash_materials = defaultdict(set)
for sample in evaluation_samples:
    normalized_abstract = re.sub(r'\s+', ' ', sample['text'].lower()).strip()
    abstract_hash = hashlib.sha256(normalized_abstract.encode('utf-8')).hexdigest()
    abstract_hash_materials[abstract_hash].add(sample['material'])

cross_material_duplicate_hashes = {
    digest: materials
    for digest, materials in abstract_hash_materials.items()
    if len(materials) > 1
}
if cross_material_duplicate_hashes:
    raise RuntimeError(
        f'Exact abstract content overlaps across material classes: '
        f'{len(cross_material_duplicate_hashes)} hash(es).'
    )

# Stable ordering by material then numeric/string ID.
material_order = {'MOF': 0, 'COF': 1, 'HOF': 2}
evaluation_samples = sorted(
    evaluation_samples,
    key=lambda sample: (
        material_order[sample['material']],
        (0, int(sample['id'])) if sample['id'].isdigit() else (1, sample['id']),
    ),
)

EVALUATION_PATH.write_text(
    json.dumps(evaluation_samples, indent=2, ensure_ascii=False),
    encoding='utf-8',
)
FROZEN_PATH = DATA_DIR / 'final_evaluation_frozen.json'
FROZEN_PATH.write_text(
    json.dumps(evaluation_samples, indent=2, ensure_ascii=False),
    encoding='utf-8',
)

dataset_canonical = json.dumps(
    evaluation_samples,
    ensure_ascii=False,
    sort_keys=True,
    separators=(',', ':'),
)
DATASET_SHA256 = hashlib.sha256(dataset_canonical.encode('utf-8')).hexdigest()

(DATA_DIR / 'final_dataset_signature.json').write_text(
    json.dumps({
        'sha256': DATASET_SHA256,
        'selection_mode': selection_mode,
        'sample_count': len(evaluation_samples),
        'distribution': {material: int(final_distribution.get(material, 0)) for material in MATERIALS},
        'frozen_file': str(FROZEN_PATH),
        'audit_file': str(DATA_DIR / 'final_dataset_audit.csv'),
        'replacement_file': str(DATA_DIR / 'all_replacements_and_repairs.csv'),
        'cross_material_exact_abstract_overlap_count': 0,
    }, indent=2),
    encoding='utf-8',
)

print('\nFINAL DATASET AUDIT PASSED')
print('Final samples:', len(evaluation_samples))
print('Selection mode:', selection_mode)
print('Dataset SHA256:', DATASET_SHA256)
print('Frozen dataset:', FROZEN_PATH)

# -----------------------------
# 13. PRIMARY EXTRACTION DESIGN
#     Free-text relations preserve the original semantic-evaluation task.
#     Only obvious structural garbage is removed before primary scoring.
# -----------------------------
GENERIC_NODES = {
    'ti', 'ab', 'title', 'abstract', 'study', 'this study', 'research',
    'this research', 'paper', 'this paper', 'article', 'this article',
    'work', 'this work', 'author', 'authors', 'we', 'they', 'it',
    'result', 'results', 'method', 'methods', 'sentence', 'text',
}

# Canonical categories are used only by the secondary evidence audit.
# They do not constrain model generation and do not alter primary relations.
RELATION_DESCRIPTIONS = {
    'synthesized_by': 'synthesis, preparation, fabrication, assembly, or production method',
    'uses_precursor': 'precursor or starting material used to prepare the subject',
    'composed_of': 'constituent, component, guest, linker, metal, or incorporated material',
    'modified_with': 'dopant, coating, functional group, decoration, loading, or modification',
    'has_property': 'qualitative material property or measured characteristic',
    'has_value': 'numerical property value with or without a unit',
    'used_for': 'application or intended use',
    'detects': 'detected, sensed, determined, or recognized analyte',
    'adsorbs': 'adsorbed species or uptake target',
    'captures': 'captured or sequestered species',
    'catalyzes': 'catalyzed reaction or process',
    'emits': 'emitted light, signal, or radiation',
    'quenches': 'quenched emission or signal',
    'exhibits': 'displayed behaviour or phenomenon',
    'improves': 'improved or enhanced property/process',
    'compared_with': 'explicit comparison target',
}

RELATION_ALIAS_PATTERNS = [
    ('uses_precursor', [
        r'precursor', r'starting material', r'synthesi[sz]ed from',
        r'prepared from', r'derived from', r'built from',
    ]),
    ('modified_with', [
        r'modified', r'doped', r'functionalized', r'loaded', r'decorated',
        r'coated', r'activated', r'grafted', r'anchored', r'immobilized',
    ]),
    ('composed_of', [
        r'composed', r'consists?', r'contains?', r'comprises?', r'incorporates?',
        r'encapsulates?', r'component', r'constituted', r'built of', r'hybrid',
    ]),
    ('detects', [r'detect', r'sens(?:e|es|ed|ing|or)', r'determin', r'recogniz']),
    ('adsorbs', [r'adsorb', r'adsorption', r'uptake']),
    ('captures', [r'captur', r'sequestr']),
    ('catalyzes', [r'cataly', r'photocatal', r'electrocatal']),
    ('emits', [r'emit', r'emission', r'luminescen']),
    ('quenches', [r'quench']),
    ('used_for', [r'used for', r'applied for', r'application', r'employed for', r'utilized for']),
    ('has_value', [r'has value', r'value of', r'measured value', r'equals?', r'quantified as']),
    ('has_property', [
        r'has property', r'property', r'surface area', r'pore size', r'porosity',
        r'stability', r'selectivity', r'sensitivity', r'capacity', r'conductiv',
        r'quantum yield', r'fluorescen', r'performance', r'activity',
    ]),
    ('improves', [r'improv', r'enhanc', r'increas', r'promot', r'boost']),
    ('compared_with', [r'compar', r'versus', r'relative to', r'better than', r'higher than', r'lower than']),
    ('exhibits', [r'exhibit', r'display', r'demonstrat', r'show', r'possess']),
    ('synthesized_by', [
        r'synthesi[sz]', r'prepared', r'fabricat', r'assembled', r'constructed',
        r'produced', r'developed', r'formed via', r'obtained by',
    ]),
]

RELATION_CUE_PATTERNS = {
    'synthesized_by': [
        r'\bsynthesi[sz]', r'\bprepared\b', r'\bfabricat', r'\bassembled\b',
        r'\bconstructed\b', r'\bproduced\b', r'\bobtained\b', r'\bformed\b',
    ],
    'uses_precursor': [
        r'\bprecursor', r'\bstarting material', r'\bsynthesized from\b',
        r'\bprepared from\b', r'\bderived from\b',
    ],
    'composed_of': [
        r'\bcomposed\b', r'\bconsist', r'\bcontain', r'\bcompris', r'\bhybrid',
        r'\bcomponent', r'\bincorporat', r'\bencapsulat', r'\bconstitut',
    ],
    'modified_with': [
        r'\bmodified\b', r'\bdoped\b', r'\bfunctionalized\b', r'\bloaded\b',
        r'\bdecorated\b', r'\bcoated\b', r'\bactivated\b', r'\bgrafted\b',
    ],
    'has_property': [
        r'\bproperty\b', r'\bporosity\b', r'\bporous\b', r'\bconductiv',
        r'\bfluorescen', r'\bselectiv', r'\bsensitiv', r'\bstability\b',
        r'\bactivity\b', r'\bdurability\b', r'\bsurface area\b', r'\bcapacity\b',
        r'\bperformance\b', r'\bluminescen', r'\bquantum yield\b',
    ],
    'has_value': [r'\d'],
    'used_for': [
        r'\bused for\b', r'\bapplication', r'\bapplied for\b', r'\bemployed for\b',
        r'\butilized for\b', r'\bfor detection\b', r'\bfor sensing\b',
        r'\bfor adsorption\b', r'\bfor separation\b', r'\bfor determination\b',
    ],
    'detects': [r'\bdetect', r'\bsens(?:e|es|ed|ing|or)', r'\bdetermin', r'\brecognition\b'],
    'adsorbs': [r'\badsorb', r'\badsorption\b', r'\buptake\b'],
    'captures': [r'\bcaptur', r'\bsequestr'],
    'catalyzes': [r'\bcataly', r'\bphotocatal', r'\belectrocatal'],
    'emits': [r'\bemit', r'\bemission\b', r'\bluminescen'],
    'quenches': [r'\bquench'],
    'exhibits': [r'\bexhibit', r'\bdisplay', r'\bdemonstrat', r'\bshowed\b', r'\bshows\b', r'\bpossess'],
    'improves': [r'\bimprov', r'\benhanc', r'\bincreas', r'\bpromot', r'\bboost'],
    'compared_with': [r'\bcompar', r'\bversus\b', r'\bthan\b', r'\brelative to\b'],
}

METHOD_OBJECT_PATTERN = re.compile(
    r'\b(?:method|route|process|approach|procedure|strategy|technique|reaction|'
    r'synthesis|assembly|solvothermal|hydrothermal|microwave|sonochemical|'
    r'mechanochemical|electrochemical|pyrolysis|calcination|heating|stirring|'
    r'evaporation|precipitation|polymerization|condensation|self-assembly|'
    r'one-pot|one-step|two-step|in situ)\b',
    re.IGNORECASE,
)

# -----------------------------
# 14. STRUCTURED OUTPUT SCHEMA AND ZERO-SHOT PROMPTS
#     Relation wording is free text. No few-shot demonstrations are used.
# -----------------------------
TRIPLE_OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {
        'triples': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'start_node': {'type': 'string'},
                    'relationship': {'type': 'string'},
                    'end_node': {'type': 'string'},
                },
                'required': ['start_node', 'relationship', 'end_node'],
                'additionalProperties': False,
            },
            'maxItems': 25,
        },
    },
    'required': ['triples'],
    'additionalProperties': False,
}

PROMPT_VERSION = 'smooth-free-relation-zero-shot-v1'
PRIMARY_FILTER_VERSION = 'light-garbage-and-exact-dedup-v1'
VALIDATION_VERSION = 'secondary-same-sentence-evidence-audit-v1'
MODEL_OPTIONS = {
    'temperature': 0,
    'num_predict': 768,
    'num_ctx': 8192,
}


def build_naive_prompt(abstract, material):
    return (
        f'Extract knowledge-graph triples from the following {material} framework-material abstract.\n\n'
        'Return concise scientific triples using exactly these fields: '
        'start_node, relationship, end_node.\n'
        'Use only information stated in the abstract. '
        'Use a short natural-language relationship phrase. '
        'Do not add explanations, sentence numbers, or facts from the title.\n\n'
        f'ABSTRACT\n{abstract}'
    )


def build_engineered_prompt(abstract, material):
    return (
        f'Extract scientifically meaningful knowledge-graph triples from the following '
        f'{material} framework-material abstract.\n\n'
        'INSTRUCTIONS\n'
        '1. Use only facts explicitly supported by the abstract.\n'
        '2. Each triple must contain start_node, relationship, and end_node.\n'
        '3. Use concise material, component, synthesis, property, numerical-value, analyte, '
        'reaction, and application expressions as nodes.\n'
        '4. Use a short natural-language relationship phrase that preserves the meaning in the abstract.\n'
        '5. Prefer wording copied or closely paraphrased from the abstract.\n'
        '6. Do not use TI, AB, title, abstract, study, paper, work, authors, sentence labels, '
        'or complete sentences as nodes.\n'
        '7. Do not infer unstated scientific facts.\n'
        '8. Do not repeat an identical triple.\n'
        '9. Return an empty triples array only when the abstract contains no extractable fact.\n'
        '10. Return only the structured JSON object requested by the schema.\n\n'
        f'ABSTRACT\n{abstract}'
    )

# -----------------------------
# 15. OUTPUT PARSER + LIGHT PRIMARY CLEANING
# -----------------------------
def structural_valid_item(item):
    return (
        isinstance(item, dict)
        and REFERENCE_KEYS.issubset(item)
        and all(isinstance(item.get(key), str) for key in REFERENCE_KEYS)
        and all(bool(item.get(key, '').strip()) for key in REFERENCE_KEYS)
    )


def parse_model_output(raw_output):
    raw_output = '' if raw_output is None else str(raw_output)
    diagnostics = {
        'raw_nonempty': bool(raw_output.strip()),
        'full_json_success': False,
        'salvage_success': False,
        'schema_container_valid': False,
        'structural_valid_items': [],
        'structural_valid_count': 0,
        'schema_invalid_count': 0,
    }

    cleaned = re.sub(r'```json|```', '', raw_output.strip(), flags=re.IGNORECASE).strip()
    parsed = None
    try:
        parsed = json.loads(cleaned)
        diagnostics['full_json_success'] = True
    except json.JSONDecodeError:
        start = cleaned.find('{')
        end = cleaned.rfind('}')
        if start >= 0 and end > start:
            try:
                parsed = json.loads(cleaned[start:end + 1])
                diagnostics['salvage_success'] = True
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        return diagnostics
    triples = parsed.get('triples', [])
    if not isinstance(triples, list):
        return diagnostics

    diagnostics['schema_container_valid'] = True
    valid_items = [item for item in triples if structural_valid_item(item)]
    diagnostics['structural_valid_items'] = valid_items
    diagnostics['structural_valid_count'] = len(valid_items)
    diagnostics['schema_invalid_count'] = len(triples) - len(valid_items)
    return diagnostics


def normalize_evidence_text(value):
    value = html.unescape(str(value)).lower()
    replacements = {
        'co₂': 'co2', 'h₂': 'h2', 'ch₄': 'ch4', 'n₂': 'n2', 'o₂': 'o2',
        'm²': 'm2', 'cm²': 'cm2', 'cm³': 'cm3', 'μ': 'u', 'µ': 'u',
        '–': '-', '—': '-', '−': '-', '·': ' ',
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = re.sub(r'<[^>]+>', ' ', value)
    value = re.sub(r'[^a-z0-9@+./%\- ]+', ' ', value)
    return re.sub(r'\s+', ' ', value).strip()


def token_count(value):
    return len(re.findall(r'\b[\w@+./%\-]+\b', str(value)))


def clean_primary_items(items, title=''):
    accepted = []
    rejected = []
    seen = set()
    title_normalized = normalize_evidence_text(title)

    for item in items:
        cleaned = {
            'start_node': re.sub(r'\s+', ' ', item['start_node']).strip(' \t\n,;:'),
            'relationship': re.sub(r'\s+', ' ', item['relationship']).strip(' \t\n,;:'),
            'end_node': re.sub(r'\s+', ' ', item['end_node']).strip(' \t\n,;:'),
        }
        start_norm = normalize_evidence_text(cleaned['start_node'])
        rel_norm = normalize_evidence_text(cleaned['relationship'])
        end_norm = normalize_evidence_text(cleaned['end_node'])
        reasons = []

        if not start_norm or not rel_norm or not end_norm:
            reasons.append('empty_after_cleaning')
        if start_norm in GENERIC_NODES:
            reasons.append('generic_start_node')
        if end_norm in GENERIC_NODES:
            reasons.append('generic_end_node')
        if re.fullmatch(r's\d+', start_norm):
            reasons.append('sentence_label_as_start')
        if re.fullmatch(r's\d+', end_norm):
            reasons.append('sentence_label_as_end')
        if title_normalized and start_norm == title_normalized:
            reasons.append('title_as_start_node')
        if title_normalized and end_norm == title_normalized:
            reasons.append('title_as_end_node')
        if start_norm == end_norm:
            reasons.append('identical_start_and_end')
        if token_count(cleaned['start_node']) > 35:
            reasons.append('start_node_is_sentence_or_paragraph')
        if token_count(cleaned['end_node']) > 35:
            reasons.append('end_node_is_sentence_or_paragraph')
        if token_count(cleaned['relationship']) > 15:
            reasons.append('relationship_too_long')

        key = (start_norm, rel_norm, end_norm)
        if key in seen:
            reasons.append('exact_duplicate_triple')

        if reasons:
            rejected.append({'item': cleaned, 'reasons': sorted(set(reasons))})
            continue

        accepted.append(cleaned)
        seen.add(key)

    reason_counter = Counter()
    for row in rejected:
        reason_counter.update(row['reasons'])
    return {
        'accepted_triples': accepted,
        'accepted_count': len(accepted),
        'rejected_items': rejected,
        'rejected_count': len(rejected),
        'rejection_reason_counts': dict(reason_counter),
    }

# -----------------------------
# 16. SECONDARY POST-HOC EVIDENCE AUDIT
#     This does not remove triples from the primary semantic evaluation.
# -----------------------------
def canonicalize_relation(relationship):
    normalized = normalize_evidence_text(relationship)
    for canonical, patterns in RELATION_ALIAS_PATTERNS:
        if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in patterns):
            return canonical
    return None


def relationship_has_cue(canonical_relation, sentence):
    return any(
        re.search(pattern, sentence, flags=re.IGNORECASE) is not None
        for pattern in RELATION_CUE_PATTERNS.get(canonical_relation, [])
    )


def same_sentence_candidates(start_node, end_node, sentences):
    start_normalized = normalize_evidence_text(start_node)
    end_normalized = normalize_evidence_text(end_node)
    candidates = []
    for sentence_id, sentence in enumerate(sentences, start=1):
        sentence_normalized = normalize_evidence_text(sentence)
        if start_normalized in sentence_normalized and end_normalized in sentence_normalized:
            candidates.append((sentence_id, sentence))
    return candidates


def relation_semantic_guard(canonical_relation, start_node, end_node, sentence):
    reasons = []
    if not relationship_has_cue(canonical_relation, sentence):
        reasons.append('relationship_cue_absent')
    if canonical_relation == 'has_value' and not re.search(r'\d', end_node):
        reasons.append('has_value_without_numeric_object')
    if canonical_relation == 'synthesized_by' and not METHOD_OBJECT_PATTERN.search(end_node):
        reasons.append('synthesized_by_object_not_method')
    if canonical_relation == 'uses_precursor' and METHOD_OBJECT_PATTERN.search(end_node):
        reasons.append('uses_precursor_object_looks_like_method')
    return reasons


def validate_evidence_items(items, abstract, title=''):
    sentences = split_sentences(abstract)
    accepted_triples = []
    accepted_with_evidence = []
    rejected_items = []
    seen = set()

    for item in items:
        start_node = item['start_node']
        relationship = item['relationship']
        end_node = item['end_node']
        canonical_relation = canonicalize_relation(relationship)
        reasons = []

        if canonical_relation is None:
            reasons.append('unsupported_relation_for_evidence_audit')

        support = None
        if not reasons:
            candidates = same_sentence_candidates(start_node, end_node, sentences)
            if not candidates:
                reasons.append('nodes_not_in_same_sentence')
            else:
                accumulated = []
                for sentence_id, sentence in candidates:
                    guard_reasons = relation_semantic_guard(
                        canonical_relation, start_node, end_node, sentence
                    )
                    if not guard_reasons:
                        support = (sentence_id, sentence)
                        break
                    accumulated.extend(guard_reasons)
                if support is None:
                    reasons.extend(accumulated or ['relation_not_supported'])

        key = (
            normalize_evidence_text(start_node),
            normalize_evidence_text(relationship),
            normalize_evidence_text(end_node),
        )
        if key in seen:
            reasons.append('duplicate_triple')

        if reasons:
            rejected_items.append({
                'item': dict(item),
                'canonical_relationship': canonical_relation,
                'reasons': sorted(set(reasons)),
            })
            continue

        evidence_sentence_id, evidence_sentence = support
        scoring_triple = {
            'start_node': start_node,
            'relationship': relationship,
            'end_node': end_node,
        }
        accepted_triples.append(scoring_triple)
        accepted_with_evidence.append({
            **scoring_triple,
            'canonical_relationship': canonical_relation,
            'evidence_sentence_id': evidence_sentence_id,
            'evidence_sentence': evidence_sentence,
        })
        seen.add(key)

    reason_counter = Counter()
    for row in rejected_items:
        reason_counter.update(row['reasons'])
    return {
        'accepted_triples': accepted_triples,
        'accepted_with_evidence': accepted_with_evidence,
        'accepted_count': len(accepted_triples),
        'rejected_items': rejected_items,
        'rejected_count': len(rejected_items),
        'rejection_reason_counts': dict(reason_counter),
    }

# -----------------------------
# 17. OLLAMA GENERATION
# -----------------------------
def ollama_generate(model, prompt, max_retries=3):
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
        'think': False,
        'keep_alive': '10m',
        'format': TRIPLE_OUTPUT_SCHEMA,
        'options': MODEL_OPTIONS,
    }
    last_error = ''
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                f'{OLLAMA_URL}/api/generate',
                json=payload,
                timeout=900,
            )
            response.raise_for_status()
            data = response.json()
            return {
                'success': True,
                'response': data.get('response', ''),
                'total_duration': data.get('total_duration'),
                'load_duration': data.get('load_duration'),
                'prompt_eval_count': data.get('prompt_eval_count'),
                'prompt_eval_duration': data.get('prompt_eval_duration'),
                'eval_count': data.get('eval_count'),
                'eval_duration': data.get('eval_duration'),
                'error': '',
            }
        except Exception as error:
            last_error = str(error)
            print(f'Attempt {attempt}/{max_retries} failed:', last_error)
            time.sleep(5)
    return {
        'success': False,
        'response': '',
        'total_duration': None,
        'load_duration': None,
        'prompt_eval_count': None,
        'prompt_eval_duration': None,
        'eval_count': None,
        'eval_duration': None,
        'error': last_error,
    }

# -----------------------------
# 18. EXPERIMENT SIGNATURE / RESUME FILES
# -----------------------------
RESULTS_JSONL = RESULT_DIR / 'all_results.jsonl'
TIMING_JSONL = RESULT_DIR / 'timing_log.jsonl'
FAILED_JSONL = RESULT_DIR / 'failed_runs.jsonl'
SIGNATURE_PATH = RESULT_DIR / 'experiment_signature.json'
FINAL_RESULTS_JSON = RESULT_DIR / 'all_results.json'


def load_jsonl(path):
    records = []
    if not Path(path).exists():
        return records
    with open(path, 'r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print('Skipping corrupted line', line_number, 'in', Path(path).name)
    return records


experiment_configuration = {
    'dataset_sha256': DATASET_SHA256,
    'models': MODELS,
    'styles': STYLES,
    'prompt_version': PROMPT_VERSION,
    'primary_filter_version': PRIMARY_FILTER_VERSION,
    'validation_version': VALIDATION_VERSION,
    'model_options': MODEL_OPTIONS,
    'free_text_relationships': True,
    'relation_alias_patterns_for_secondary_audit': RELATION_ALIAS_PATTERNS,
    'relation_cues_for_secondary_audit': RELATION_CUE_PATTERNS,
    'schema': TRIPLE_OUTPUT_SCHEMA,
    'structured_decoding': True,
    'model_input': 'clean_abstract_without_title_sentence_numbers_or_examples',
    'primary_scoring_stage': 'lightly_cleaned_structural_triples',
    'evidence_stage_role': 'secondary_conservative_audit',
    'expected_runs': len(MODELS) * len(STYLES) * len(evaluation_samples),
}
experiment_canonical = json.dumps(
    experiment_configuration,
    ensure_ascii=False,
    sort_keys=True,
    separators=(',', ':'),
)
EXPERIMENT_SHA256 = hashlib.sha256(experiment_canonical.encode('utf-8')).hexdigest()
new_signature = {'sha256': EXPERIMENT_SHA256, 'configuration': experiment_configuration}

old_signature = None
if SIGNATURE_PATH.exists():
    try:
        old_signature = json.loads(SIGNATURE_PATH.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        old_signature = None

results_exist = RESULTS_JSONL.exists() and RESULTS_JSONL.stat().st_size > 0
signature_changed = old_signature is not None and old_signature.get('sha256') != EXPERIMENT_SHA256
unsigned_results_exist = results_exist and old_signature is None

if signature_changed or unsigned_results_exist:
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    print('\nArchiving incompatible experiment files...')
    for path in [
        RESULTS_JSONL, TIMING_JSONL, FAILED_JSONL, SIGNATURE_PATH,
        FINAL_RESULTS_JSON,
        RESULT_DIR / 'scores_per_sample.csv',
        RESULT_DIR / 'score_summary.csv',
        RESULT_DIR / 'bootstrap_ci.csv',
        RESULT_DIR / 'paired_prompt_comparison.csv',
    ]:
        if path.exists():
            archived = path.with_name(f'{path.stem}_OLD_{timestamp}{path.suffix}')
            path.rename(archived)
            print('Archived:', archived.name)

SIGNATURE_PATH.write_text(
    json.dumps(new_signature, indent=2, ensure_ascii=False),
    encoding='utf-8',
)
print('\nExperiment signature:', EXPERIMENT_SHA256)

# -----------------------------
# 19. DETERMINISTIC UNIT TESTS + MODEL/SCHEMA SMOKE TEST
# -----------------------------
primary_unit_items = [
    {'start_node': 'test material', 'relationship': 'detects', 'end_node': 'copper ions'},
    {'start_node': 'S1', 'relationship': 'related to', 'end_node': 'S2'},
    {'start_node': 'test material', 'relationship': 'detects', 'end_node': 'copper ions'},
]
primary_unit_result = clean_primary_items(primary_unit_items, title='')
if primary_unit_result['accepted_count'] != 1:
    raise RuntimeError(
        'Light primary-cleaning unit test failed: '
        + json.dumps(primary_unit_result, ensure_ascii=False)
    )
print('\nLight primary-cleaning unit test: PASSED')

validator_unit_abstract = 'The test material detects copper ions.'
validator_unit_items = [
    {'start_node': 'test material', 'relationship': 'detects', 'end_node': 'copper ions'}
]
validator_unit_result = validate_evidence_items(
    validator_unit_items,
    validator_unit_abstract,
    title='',
)
if validator_unit_result['accepted_count'] != 1:
    raise RuntimeError(
        'Secondary evidence-validator unit test failed: '
        + json.dumps(validator_unit_result, ensure_ascii=False)
    )
print('Secondary evidence-validator unit test: PASSED')

smoke_sample = next(
    (
        sample for sample in evaluation_samples
        if sample['material'] == 'MOF' and sample['id'] == '10961'
    ),
    None,
)
if smoke_sample is None:
    smoke_terms = [
        'used for', 'detect', 'adsorption', 'adsorb', 'capture', 'cataly',
        'emission', 'fluorescence', 'surface area', 'has been synthesized',
    ]
    smoke_sample = max(
        evaluation_samples,
        key=lambda sample: sum(term in sample['text'].lower() for term in smoke_terms),
    )

print('\n' + '=' * 72)
print('SMOOTH CORRECTED MODEL/SCHEMA SMOKE TEST')
print('=' * 72)
print('Smoke-test model: qwen3:1.7b')
print('Material:', smoke_sample['material'])
print('Sample ID:', smoke_sample['id'])
print('Title excluded from prompt:', smoke_sample['title'][:180])

smoke_prompt = build_engineered_prompt(smoke_sample['text'], smoke_sample['material'])
smoke_start = time.time()
smoke_generation = ollama_generate('qwen3:1.7b', smoke_prompt)
smoke_elapsed = time.time() - smoke_start
smoke_parsed = parse_model_output(smoke_generation['response'])
smoke_primary = clean_primary_items(
    smoke_parsed['structural_valid_items'],
    smoke_sample['title'],
)
smoke_evidence = validate_evidence_items(
    smoke_primary['accepted_triples'],
    smoke_sample['text'],
    smoke_sample['title'],
)

print('Generation success:', smoke_generation['success'])
print('Elapsed seconds:', round(smoke_elapsed, 2))
print('Structured JSON success:', smoke_parsed['full_json_success'])
print('Schema container valid:', smoke_parsed['schema_container_valid'])
print('Structurally valid triples:', smoke_parsed['structural_valid_count'])
print('Primary retained triples:', smoke_primary['accepted_count'])
print('Primary light-filter rejections:', smoke_primary['rejected_count'])
print('Secondary evidence-grounded candidates:', smoke_evidence['accepted_count'])
print('Secondary evidence rejection reasons:', smoke_evidence['rejection_reason_counts'])
print('\nRaw output:')
print(smoke_generation['response'][:3000])
print('\nPrimary triples:')
print(json.dumps(smoke_primary['accepted_triples'], indent=2, ensure_ascii=False))
print('\nEvidence-grounded candidates (secondary only):')
print(json.dumps(smoke_evidence['accepted_with_evidence'], indent=2, ensure_ascii=False))

if not smoke_generation['success']:
    raise RuntimeError('Smoke-test generation failed.')
if not smoke_parsed['raw_nonempty']:
    raise RuntimeError('Smoke-test model returned an empty response.')
if not smoke_parsed['full_json_success']:
    raise RuntimeError('Smoke test did not return a complete JSON object.')
if not smoke_parsed['schema_container_valid']:
    raise RuntimeError('Smoke-test JSON does not contain a valid triples array.')
if smoke_primary['accepted_count'] == 0:
    raise RuntimeError('Smoke test produced no primary retained triples.')

ollama_ps = subprocess.run(['ollama', 'ps'], text=True, capture_output=True)
print('\nOllama processor status:')
print((ollama_ps.stdout or ollama_ps.stderr).strip())
if ollama_ps.returncode != 0:
    raise RuntimeError('Could not verify Ollama processor status with ollama ps.')
if 'GPU' not in ollama_ps.stdout.upper():
    raise RuntimeError(
        'Ollama is not using the GPU. Restart the Colab runtime with T4 GPU '
        'and rerun this same one-cell notebook.'
    )

if smoke_evidence['accepted_count'] == 0:
    print(
        '\nNOTE: Zero secondary evidence-grounded candidates do not stop the study. '
        'Primary semantic evaluation uses the lightly cleaned triples above.'
    )

print('\nSMOOTH MODEL/SCHEMA SMOKE TEST PASSED')

# -----------------------------
# 20. RESUME-SAFE FULL 960-RUN INFERENCE
# -----------------------------
existing_results = load_jsonl(RESULTS_JSONL)
completed_keys = {
    (record['model'], record['style'], str(record['id']), record['material'])
    for record in existing_results
    if record.get('experiment_signature') == EXPERIMENT_SHA256
}
EXPECTED_TOTAL = len(MODELS) * len(STYLES) * len(evaluation_samples)
print('\nAlready completed:', len(completed_keys))
print('Expected total:', EXPECTED_TOTAL)

session_start = time.time()
for model in MODELS:
    for style in STYLES:
        print('\n' + '=' * 72)
        print(model, '|', style)
        print('=' * 72)

        for sample_position, sample in enumerate(evaluation_samples, start=1):
            run_key = (model, style, str(sample['id']), sample['material'])
            if run_key in completed_keys:
                continue

            prompt = (
                build_naive_prompt(sample['text'], sample['material'])
                if style == 'naive'
                else build_engineered_prompt(sample['text'], sample['material'])
            )
            run_start = time.time()
            generation = ollama_generate(model, prompt)
            elapsed = time.time() - run_start

            if not generation['success']:
                failure_record = {
                    'model': model,
                    'style': style,
                    'id': str(sample['id']),
                    'material': sample['material'],
                    'error': generation['error'],
                    'elapsed_seconds': round(elapsed, 3),
                    'prompt_version': PROMPT_VERSION,
                    'validation_version': VALIDATION_VERSION,
                    'experiment_signature': EXPERIMENT_SHA256,
                }
                with open(FAILED_JSONL, 'a', encoding='utf-8') as handle:
                    handle.write(json.dumps(failure_record, ensure_ascii=False) + '\n')
                    handle.flush()
                print('FAILED:', failure_record)
                continue

            parsed = parse_model_output(generation['response'])
            primary_cleaned = clean_primary_items(
                parsed['structural_valid_items'],
                sample['title'],
            )
            primary_predictions = primary_cleaned['accepted_triples']
            validated = validate_evidence_items(
                primary_predictions,
                sample['text'],
                sample['title'],
            )

            result_record = {
                'model': model,
                'style': style,
                'id': str(sample['id']),
                'material': sample['material'],
                'title': sample['title'],
                'raw_output': generation['response'],
                'structural_valid_items': parsed['structural_valid_items'],
                'primary_valid_items': primary_predictions,
                'primary_rejected_items': primary_cleaned['rejected_items'],
                'evidence_valid_items': validated['accepted_with_evidence'],
                'evidence_rejected_items': validated['rejected_items'],
                'predicted_primary': primary_predictions,
                'predicted_schema': primary_predictions,
                'predicted_evidence': validated['accepted_triples'],
                # Compatibility alias: primary predictions are lightly cleaned, not evidence-filtered.
                'predicted': primary_predictions,
                'reference': sample['reference'],
                'generation_success': True,
                'raw_nonempty': parsed['raw_nonempty'],
                'structured_json_success': parsed['full_json_success'],
                'schema_container_valid': parsed['schema_container_valid'],
                'salvage_success': parsed['salvage_success'],
                'structural_valid_triple_count': parsed['structural_valid_count'],
                'primary_valid_triple_count': primary_cleaned['accepted_count'],
                'schema_valid_triple_count': primary_cleaned['accepted_count'],
                'schema_invalid_object_count': parsed['schema_invalid_count'],
                'primary_rejected_count': primary_cleaned['rejected_count'],
                'primary_rejection_reason_counts': primary_cleaned['rejection_reason_counts'],
                'evidence_valid_triple_count': validated['accepted_count'],
                'rejected_evidence_count': validated['rejected_count'],
                'evidence_rejection_reason_counts': validated['rejection_reason_counts'],
                'rejection_reason_counts': validated['rejection_reason_counts'],
                'has_primary_valid_triple': primary_cleaned['accepted_count'] > 0,
                'has_schema_valid_triple': primary_cleaned['accepted_count'] > 0,
                'has_evidence_valid_triple': validated['accepted_count'] > 0,
                'elapsed_seconds': round(elapsed, 3),
                'total_duration_ns': generation['total_duration'],
                'load_duration_ns': generation['load_duration'],
                'prompt_eval_count': generation['prompt_eval_count'],
                'prompt_eval_duration_ns': generation['prompt_eval_duration'],
                'eval_count': generation['eval_count'],
                'eval_duration_ns': generation['eval_duration'],
                'prompt_version': PROMPT_VERSION,
                'validation_version': VALIDATION_VERSION,
                'experiment_signature': EXPERIMENT_SHA256,
                'dataset_signature': DATASET_SHA256,
                'model_input': 'clean_abstract_without_title_sentence_numbers_or_examples',
                'structured_decoding': True,
                'primary_filter': PRIMARY_FILTER_VERSION,
                'primary_scoring': 'semantic_agreement_of_lightly_cleaned_triples',
                'evidence_assignment': 'secondary_automatic_posthoc_same_sentence',
            }

            with open(RESULTS_JSONL, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(result_record, ensure_ascii=False) + '\n')
                handle.flush()

            timing_record = {
                'model': model,
                'style': style,
                'id': str(sample['id']),
                'material': sample['material'],
                'seconds': round(elapsed, 3),
                'experiment_signature': EXPERIMENT_SHA256,
            }
            with open(TIMING_JSONL, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(timing_record, ensure_ascii=False) + '\n')
                handle.flush()

            completed_keys.add(run_key)
            session_minutes = (time.time() - session_start) / 60
            print(
                f'Overall {len(completed_keys)}/{EXPECTED_TOTAL}'
                f' | Current {sample_position}/120'
                f' | {sample["material"]}'
                f' | ID {sample["id"]}'
                f' | structural={parsed["structural_valid_count"]}'
                f' | primary={primary_cleaned["accepted_count"]}'
                f' | evidence={validated["accepted_count"]}'
                f' | {elapsed:.1f}s'
                f' | session={session_minutes:.1f} min'
            )

# -----------------------------
# 21. COMPLETENESS CHECK
# -----------------------------
raw_results = load_jsonl(RESULTS_JSONL)
deduplicated = {}
for record in raw_results:
    if record.get('experiment_signature') != EXPERIMENT_SHA256:
        continue
    key = (record['model'], record['style'], str(record['id']), record['material'])
    deduplicated[key] = record

expected_keys = {
    (model, style, str(sample['id']), sample['material'])
    for model in MODELS
    for style in STYLES
    for sample in evaluation_samples
}
missing_keys = expected_keys - set(deduplicated)

print('\n' + '=' * 72)
print('FINAL INFERENCE STATUS')
print('=' * 72)
print('Stored unique runs:', len(deduplicated))
print('Expected runs:', len(expected_keys))
print('Missing runs:', len(missing_keys))

if missing_keys:
    print('First missing runs:', list(missing_keys)[:20])
    raise RuntimeError(
        'Inference is incomplete. Rerun this same single cell. '
        'The frozen dataset and compatible completed runs will be reused/skipped.'
    )

all_results = list(deduplicated.values())
FINAL_RESULTS_JSON.write_text(
    json.dumps(all_results, indent=2, ensure_ascii=False),
    encoding='utf-8',
)
print('All 960 runs completed:', FINAL_RESULTS_JSON)

# -----------------------------
# 22. STRUCTURAL, PRIMARY-CLEANING, AND SECONDARY-EVIDENCE SUMMARY
# -----------------------------
quality_rows = []
primary_rejection_counter = Counter()
evidence_rejection_counter = Counter()
for record in all_results:
    structural_count = int(record.get('structural_valid_triple_count', 0))
    primary_count = int(record.get('primary_valid_triple_count', 0))
    evidence_count = int(record.get('evidence_valid_triple_count', 0))
    quality_rows.append({
        'model': record['model'],
        'style': record['style'],
        'material': record['material'],
        'structured_json_success': bool(record['structured_json_success']),
        'schema_container_valid': bool(record.get('schema_container_valid', False)),
        'structural_triples': structural_count,
        'primary_triples': primary_count,
        'primary_light_filter_rejections': int(record.get('primary_rejected_count', 0)),
        'evidence_valid_triples': evidence_count,
        'evidence_rejections': int(record.get('rejected_evidence_count', 0)),
        'primary_retention_rate': primary_count / structural_count if structural_count else 0.0,
        'evidence_retention_rate': evidence_count / primary_count if primary_count else 0.0,
        'zero_primary_output': primary_count == 0,
        'zero_evidence_output': evidence_count == 0,
        'elapsed_seconds': float(record['elapsed_seconds']),
    })
    primary_rejection_counter.update(record.get('primary_rejection_reason_counts', {}))
    evidence_rejection_counter.update(record.get('evidence_rejection_reason_counts', {}))

quality_df = pd.DataFrame(quality_rows)
quality_summary = (
    quality_df.groupby(['model', 'style'])
    .agg(
        n=('material', 'count'),
        constrained_json_success_rate=('structured_json_success', 'mean'),
        schema_container_valid_rate=('schema_container_valid', 'mean'),
        mean_structural_triples=('structural_triples', 'mean'),
        mean_primary_triples=('primary_triples', 'mean'),
        mean_primary_retention_rate=('primary_retention_rate', 'mean'),
        mean_evidence_valid_triples=('evidence_valid_triples', 'mean'),
        mean_evidence_retention_rate=('evidence_retention_rate', 'mean'),
        zero_primary_output_rate=('zero_primary_output', 'mean'),
        zero_evidence_output_rate=('zero_evidence_output', 'mean'),
        mean_elapsed_seconds=('elapsed_seconds', 'mean'),
    )
    .reset_index()
)
quality_df.to_csv(RESULT_DIR / 'quality_per_run.csv', index=False)
quality_summary.to_csv(RESULT_DIR / 'quality_summary.csv', index=False)

primary_rejection_summary = pd.DataFrame(
    sorted(primary_rejection_counter.items(), key=lambda item: (-item[1], item[0])),
    columns=['primary_rejection_reason', 'count'],
)
primary_rejection_summary.to_csv(
    RESULT_DIR / 'primary_light_filter_rejection_summary.csv', index=False
)

evidence_rejection_summary = pd.DataFrame(
    sorted(evidence_rejection_counter.items(), key=lambda item: (-item[1], item[0])),
    columns=['evidence_rejection_reason', 'count'],
)
evidence_rejection_summary.to_csv(
    RESULT_DIR / 'secondary_evidence_rejection_summary.csv', index=False
)

display(quality_summary)
display(primary_rejection_summary.head(20))
display(evidence_rejection_summary.head(20))

# -----------------------------
# 23. SENTENCE-BERT + HUNGARIAN SCORING
#     PRIMARY: lightly cleaned triples.
#     SECONDARY: conservative evidence-grounded subset.
# -----------------------------
THRESHOLDS = [0.70, 0.75, 0.80, 0.85]
PRIMARY_THRESHOLD = 0.75
EMBEDDING_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def normalized_triple_tuple(triple):
    return (
        normalize_evidence_text(triple.get('start_node', '')),
        normalize_evidence_text(triple.get('relationship', '')),
        normalize_evidence_text(triple.get('end_node', '')),
    )


def exact_prf(predicted, reference):
    predicted_set = {normalized_triple_tuple(item) for item in predicted}
    reference_set = {normalized_triple_tuple(item) for item in reference}
    predicted_set.discard(('', '', ''))
    reference_set.discard(('', '', ''))
    true_positive = len(predicted_set & reference_set)
    precision = true_positive / len(predicted_set) if predicted_set else 0.0
    recall = true_positive / len(reference_set) if reference_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def whole_triple_text(triple):
    return (
        f"{triple.get('start_node', '')} [REL] "
        f"{triple.get('relationship', '')} [OBJ] "
        f"{triple.get('end_node', '')}"
    )


unique_whole_texts = set()
unique_components = set()
for record in all_results:
    for field in ['predicted_primary', 'predicted_evidence', 'reference']:
        for triple in record.get(field, []):
            unique_whole_texts.add(whole_triple_text(triple))
            unique_components.update([
                str(triple.get('start_node', '')),
                str(triple.get('relationship', '')),
                str(triple.get('end_node', '')),
            ])

unique_whole_texts = sorted(unique_whole_texts)
unique_components = sorted(unique_components)
print('Encoding unique whole triples:', len(unique_whole_texts))
whole_vectors = embedding_model.encode(
    unique_whole_texts,
    batch_size=128,
    show_progress_bar=True,
    normalize_embeddings=True,
)
whole_embedding = {text: vector for text, vector in zip(unique_whole_texts, whole_vectors)}

print('Encoding unique triple components:', len(unique_components))
component_vectors = embedding_model.encode(
    unique_components,
    batch_size=256,
    show_progress_bar=True,
    normalize_embeddings=True,
)
component_embedding = {text: vector for text, vector in zip(unique_components, component_vectors)}


def whole_similarity_matrix(predicted, reference):
    if not predicted or not reference:
        return np.zeros((len(predicted), len(reference)), dtype=float)
    pred_matrix = np.vstack([whole_embedding[whole_triple_text(item)] for item in predicted])
    ref_matrix = np.vstack([whole_embedding[whole_triple_text(item)] for item in reference])
    return np.clip(pred_matrix @ ref_matrix.T, -1.0, 1.0)


def component_similarity_matrix(predicted, reference):
    matrix = np.zeros((len(predicted), len(reference)), dtype=float)
    for row_index, pred in enumerate(predicted):
        for col_index, ref in enumerate(reference):
            similarities = []
            for key in ['start_node', 'relationship', 'end_node']:
                pred_vector = component_embedding[str(pred.get(key, ''))]
                ref_vector = component_embedding[str(ref.get(key, ''))]
                similarities.append(float(np.dot(pred_vector, ref_vector)))
            matrix[row_index, col_index] = float(np.mean(similarities))
    return np.clip(matrix, -1.0, 1.0)


def hungarian_prf(similarity_matrix, threshold):
    n_pred, n_ref = similarity_matrix.shape
    if n_pred == 0 or n_ref == 0:
        return 0.0, 0.0, 0.0, 0
    row_indices, col_indices = linear_sum_assignment(-similarity_matrix)
    matches = sum(
        similarity_matrix[row_index, col_index] >= threshold
        for row_index, col_index in zip(row_indices, col_indices)
    )
    precision = matches / n_pred if n_pred else 0.0
    recall = matches / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, int(matches)


score_rows = []
for result_index, record in enumerate(all_results, start=1):
    score_record = {
        'model': record['model'],
        'style': record['style'],
        'sample_id': str(record['id']),
        'material': record['material'],
        'primary_prediction_count': len(record.get('predicted_primary', [])),
        'evidence_prediction_count': len(record.get('predicted_evidence', [])),
        'reference_count': len(record.get('reference', [])),
    }

    for stage, prediction_field in [
        ('primary', 'predicted_primary'),
        ('evidence', 'predicted_evidence'),
    ]:
        predicted = record.get(prediction_field, [])
        reference = record.get('reference', [])
        exact_precision, exact_recall, exact_f1 = exact_prf(predicted, reference)
        score_record[f'{stage}_exact_precision'] = exact_precision
        score_record[f'{stage}_exact_recall'] = exact_recall
        score_record[f'{stage}_exact_f1'] = exact_f1

        whole_similarity = whole_similarity_matrix(predicted, reference)
        component_similarity = component_similarity_matrix(predicted, reference)

        for threshold in THRESHOLDS:
            tag = str(threshold).replace('.', '')
            precision, recall, f1, matches = hungarian_prf(whole_similarity, threshold)
            score_record[f'{stage}_whole_precision_t{tag}'] = precision
            score_record[f'{stage}_whole_recall_t{tag}'] = recall
            score_record[f'{stage}_whole_f1_t{tag}'] = f1
            score_record[f'{stage}_whole_matches_t{tag}'] = matches

            precision, recall, f1, matches = hungarian_prf(component_similarity, threshold)
            score_record[f'{stage}_component_precision_t{tag}'] = precision
            score_record[f'{stage}_component_recall_t{tag}'] = recall
            score_record[f'{stage}_component_f1_t{tag}'] = f1
            score_record[f'{stage}_component_matches_t{tag}'] = matches

    score_rows.append(score_record)
    if result_index % 100 == 0:
        print(f'Scored {result_index}/{len(all_results)}')

scores = pd.DataFrame(score_rows)
SCORES_PATH = RESULT_DIR / 'scores_per_sample.csv'
scores.to_csv(SCORES_PATH, index=False)

metric_columns = [
    column for column in scores.columns
    if column not in {
        'model', 'style', 'sample_id', 'material',
        'primary_prediction_count', 'evidence_prediction_count', 'reference_count',
    }
]
score_summary = (
    scores.groupby(['model', 'style'])[metric_columns]
    .mean()
    .reset_index()
)
score_summary.to_csv(RESULT_DIR / 'score_summary.csv', index=False)

primary_tag = str(PRIMARY_THRESHOLD).replace('.', '')
PRIMARY_METRIC = f'primary_whole_f1_t{primary_tag}'
print('\nPrimary metric:', PRIMARY_METRIC)
display(
    score_summary[[
        'model', 'style',
        'primary_exact_f1',
        f'primary_whole_precision_t{primary_tag}',
        f'primary_whole_recall_t{primary_tag}',
        PRIMARY_METRIC,
        f'primary_component_f1_t{primary_tag}',
        f'evidence_whole_f1_t{primary_tag}',
    ]].sort_values(PRIMARY_METRIC, ascending=False)
)

# -----------------------------
# 24. 5000-ITERATION STRATIFIED BOOTSTRAP CIs
#     + PAIRED WILCOXON + HOLM CORRECTION
# -----------------------------
BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 20260719


def stratified_bootstrap_mean(frame, metric, seed):
    rng = np.random.default_rng(seed)
    groups = {
        material: group[metric].dropna().to_numpy(dtype=float)
        for material, group in frame.groupby('material')
    }
    draws = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    for iteration in range(BOOTSTRAP_ITERATIONS):
        sampled_values = []
        for values in groups.values():
            sampled_values.extend(rng.choice(values, size=len(values), replace=True))
        draws[iteration] = float(np.mean(sampled_values))
    return draws


ci_rows = []
for group_index, ((model, style), group) in enumerate(scores.groupby(['model', 'style'])):
    draws = stratified_bootstrap_mean(
        group,
        PRIMARY_METRIC,
        BOOTSTRAP_SEED + group_index,
    )
    ci_rows.append({
        'model': model,
        'style': style,
        'n': len(group),
        'mean_f1': float(group[PRIMARY_METRIC].mean()),
        'ci95_low': float(np.quantile(draws, 0.025)),
        'ci95_high': float(np.quantile(draws, 0.975)),
    })

bootstrap_ci = pd.DataFrame(ci_rows)
bootstrap_ci.to_csv(RESULT_DIR / 'bootstrap_ci.csv', index=False)

comparison_rows = []
for model_index, (model, group) in enumerate(scores.groupby('model')):
    pivot = (
        group.pivot_table(
            index=['sample_id', 'material'],
            columns='style',
            values=PRIMARY_METRIC,
            aggfunc='first',
        )
        .dropna(subset=['naive', 'engineered'])
        .reset_index()
    )
    differences = pivot['engineered'].to_numpy() - pivot['naive'].to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED + 100 + model_index)
    difference_draws = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    grouped_materials = [group_frame for _, group_frame in pivot.groupby('material')]

    for iteration in range(BOOTSTRAP_ITERATIONS):
        sampled_differences = []
        for material_frame in grouped_materials:
            indices = rng.choice(
                np.arange(len(material_frame)),
                size=len(material_frame),
                replace=True,
            )
            sampled_differences.extend(
                material_frame['engineered'].to_numpy()[indices]
                - material_frame['naive'].to_numpy()[indices]
            )
        difference_draws[iteration] = float(np.mean(sampled_differences))

    if len(differences) == 0:
        p_value = np.nan
    elif np.allclose(differences, 0):
        p_value = 1.0
    else:
        try:
            p_value = float(wilcoxon(
                pivot['engineered'],
                pivot['naive'],
                zero_method='zsplit',
                alternative='two-sided',
            ).pvalue)
        except ValueError:
            p_value = np.nan

    comparison_rows.append({
        'model': model,
        'n_paired': len(pivot),
        'naive_mean_f1': float(pivot['naive'].mean()),
        'engineered_mean_f1': float(pivot['engineered'].mean()),
        'mean_difference': float(np.mean(differences)) if len(differences) else np.nan,
        'difference_ci95_low': float(np.quantile(difference_draws, 0.025)),
        'difference_ci95_high': float(np.quantile(difference_draws, 0.975)),
        'wilcoxon_p_raw': p_value,
    })

prompt_comparison = pd.DataFrame(comparison_rows)
prompt_comparison['wilcoxon_p_holm'] = np.nan
valid_p_mask = prompt_comparison['wilcoxon_p_raw'].notna()
if valid_p_mask.any():
    prompt_comparison.loc[valid_p_mask, 'wilcoxon_p_holm'] = multipletests(
        prompt_comparison.loc[valid_p_mask, 'wilcoxon_p_raw'],
        method='holm',
    )[1]
prompt_comparison.to_csv(RESULT_DIR / 'paired_prompt_comparison.csv', index=False)

display(bootstrap_ci.sort_values('mean_f1', ascending=False))
display(prompt_comparison)

# -----------------------------
# 25. MATERIAL-STRATIFIED SUMMARY
# -----------------------------
material_summary = (
    scores.groupby(['model', 'style', 'material'])[
        [PRIMARY_METRIC, f'primary_component_f1_t{primary_tag}', 'primary_exact_f1', f'evidence_whole_f1_t{primary_tag}']
    ]
    .mean()
    .reset_index()
)
material_summary.to_csv(RESULT_DIR / 'material_stratified_scores.csv', index=False)
display(material_summary.sort_values(PRIMARY_METRIC, ascending=False))

# -----------------------------
# 26. PUBLICATION FIGURES
# -----------------------------
MODEL_ORDER = MODELS
STYLE_ORDER = ['naive', 'engineered']

# Figure 1: F1 with bootstrap CIs.
figure, axis = plt.subplots(figsize=(10, 6))
x_positions = np.arange(len(MODEL_ORDER))
bar_width = 0.36
for style_index, style in enumerate(STYLE_ORDER):
    subset = (
        bootstrap_ci[bootstrap_ci['style'] == style]
        .set_index('model')
        .reindex(MODEL_ORDER)
    )
    positions = x_positions + (-bar_width / 2 if style_index == 0 else bar_width / 2)
    means = subset['mean_f1'].to_numpy(dtype=float)
    lower = means - subset['ci95_low'].to_numpy(dtype=float)
    upper = subset['ci95_high'].to_numpy(dtype=float) - means
    bars = axis.bar(
        positions,
        means,
        bar_width,
        label=style.capitalize(),
        yerr=np.vstack([lower, upper]),
        capsize=4,
    )
    for bar, value in zip(bars, means):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f'{value:.3f}',
            ha='center',
            va='bottom',
            fontsize=8,
        )
axis.set_xticks(x_positions)
axis.set_xticklabels(MODEL_ORDER)
axis.set_ylabel('Agreement F1 with Qwen2-72B-derived reference')
axis.set_xlabel('Small language model')
axis.set_title('Primary semantic agreement with pseudo-reference (threshold 0.75)')
axis.legend()
figure.tight_layout()
figure_1_path = RESULT_DIR / 'figure_f1_with_bootstrap_ci.png'
figure.savefig(figure_1_path, dpi=300, bbox_inches='tight')
plt.show()

# Figure 2: Evidence retention rate.
retention_plot = quality_summary.copy()
figure, axis = plt.subplots(figsize=(10, 6))
for style_index, style in enumerate(STYLE_ORDER):
    subset = (
        retention_plot[retention_plot['style'] == style]
        .set_index('model')
        .reindex(MODEL_ORDER)
    )
    positions = x_positions + (-bar_width / 2 if style_index == 0 else bar_width / 2)
    axis.bar(
        positions,
        subset['mean_evidence_retention_rate'].to_numpy(dtype=float),
        bar_width,
        label=style.capitalize(),
    )
axis.set_xticks(x_positions)
axis.set_xticklabels(MODEL_ORDER)
axis.set_ylabel('Mean secondary evidence-retention rate')
axis.set_xlabel('Small language model')
axis.set_title('Secondary audit: fraction of primary triples with conservative textual support')
axis.legend()
figure.tight_layout()
figure_2_path = RESULT_DIR / 'figure_evidence_retention_rate.png'
figure.savefig(figure_2_path, dpi=300, bbox_inches='tight')
plt.show()

print('Saved figures:')
print(figure_1_path)
print(figure_2_path)

# -----------------------------
# 27. OPTIONAL SINGLE-AUTHOR MANUAL AUDIT TEMPLATE
#     This is not independent human validation.
# -----------------------------
MANUAL_AUDIT_SEED = 2026
manual_rng = np.random.default_rng(MANUAL_AUDIT_SEED)
manual_rows = []
for material in MATERIALS:
    material_samples = [sample for sample in evaluation_samples if sample['material'] == material]
    selected_indices = manual_rng.choice(len(material_samples), size=10, replace=False)
    for selected_index in selected_indices:
        sample = material_samples[int(selected_index)]
        manual_rows.append({
            'sample_id': sample['id'],
            'material': sample['material'],
            'title': sample['title'],
            'abstract': sample['text'],
            'qwen2_72b_derived_reference_json': json.dumps(sample['reference'], ensure_ascii=False),
            'single_author_review_notes': '',
            'single_author_corrected_reference_json': '',
        })

manual_audit_path = DRIVE_PROJECT / 'single_author_manual_audit_30_samples.xlsx'
pd.DataFrame(manual_rows).to_excel(manual_audit_path, index=False, sheet_name='Manual Audit')
workbook = load_workbook(manual_audit_path)
worksheet = workbook['Manual Audit']
worksheet.freeze_panes = 'A2'
for row in worksheet.iter_rows():
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical='top')
for cell in worksheet[1]:
    cell.font = Font(bold=True)
column_widths = {1: 14, 2: 10, 3: 55, 4: 100, 5: 90, 6: 55, 7: 90}
for column_index, width in column_widths.items():
    worksheet.column_dimensions[get_column_letter(column_index)].width = width
workbook.save(manual_audit_path)
print('Single-author audit template:', manual_audit_path)

# -----------------------------
# 28. SAVE ENVIRONMENT / INTERPRETATION NOTES / BUNDLE
# -----------------------------
with open(ENV_DIR / 'pip_freeze.txt', 'w', encoding='utf-8') as handle:
    subprocess.run(
        [sys.executable, '-m', 'pip', 'freeze'],
        stdout=handle,
        text=True,
        check=True,
    )

(ENV_DIR / 'nvidia_smi.txt').write_text(
    subprocess.run(
        ['bash', '-lc', 'nvidia-smi || true'],
        capture_output=True,
        text=True,
    ).stdout,
    encoding='utf-8',
)
(ENV_DIR / 'ollama_version.txt').write_text(
    subprocess.run(
        ['bash', '-lc', 'ollama --version 2>&1 || true'],
        capture_output=True,
        text=True,
    ).stdout,
    encoding='utf-8',
)
(ENV_DIR / 'ollama_models.txt').write_text(
    subprocess.run(
        ['bash', '-lc', 'ollama list 2>&1 || true'],
        capture_output=True,
        text=True,
    ).stdout,
    encoding='utf-8',
)

runtime_info = {
    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    'python': sys.version,
    'platform': platform.platform(),
    'logical_cpus': psutil.cpu_count(logical=True),
    'ram_gb': round(psutil.virtual_memory().total / 1024**3, 3),
    'models': MODELS,
    'prompt_styles': STYLES,
    'sample_count': len(evaluation_samples),
    'expected_inference_runs': EXPECTED_TOTAL,
    'dataset_sha256': DATASET_SHA256,
    'experiment_sha256': EXPERIMENT_SHA256,
    'selection_mode': selection_mode,
    'material_seeds': MATERIAL_SEEDS,
    'embedding_model': EMBEDDING_MODEL_NAME,
    'semantic_thresholds': THRESHOLDS,
    'primary_threshold': PRIMARY_THRESHOLD,
    'bootstrap_iterations': BOOTSTRAP_ITERATIONS,
    'bootstrap_seed': BOOTSTRAP_SEED,
    'structured_decoding': True,
    'primary_filter': PRIMARY_FILTER_VERSION,
    'primary_metric': PRIMARY_METRIC,
    'evidence_filter_secondary_only': VALIDATION_VERSION,
}
(ENV_DIR / 'runtime_info.json').write_text(
    json.dumps(runtime_info, indent=2, ensure_ascii=False),
    encoding='utf-8',
)

manuscript_notes = """# Mandatory interpretation notes

- The comparison uses a Qwen2-72B-derived pseudo-reference, not independent ground truth.
- Report performance as agreement with the pseudo-reference, not true extraction accuracy.
- Primary performance uses lightly cleaned structurally valid triples and Sentence-BERT/Hungarian matching.
- The light primary filter removes only obvious garbage, sentence labels, title-as-node cases, very long node/relationship text, and exact duplicate triples.
- Free-text relationship wording is preserved for the primary evaluation; relationships are not forced into a controlled ontology.
- The Ollama JSON schema constrains output structure; constrained JSON success must not be described as spontaneous JSON-following ability.
- The same-sentence exact-span and lexical-relation check is a secondary conservative evidence audit, not the primary model score and not human truth validation.
- The evidence audit excludes coreference, entity normalization, and paraphrased node mentions; low retention must be interpreted conservatively.
- The engineered condition is a zero-shot instruction intervention, not a few-shot condition.
- The 30-sample workbook is a single-author audit template and must not be called independent human validation.
- When a paired bootstrap confidence interval crosses zero or Holm-adjusted p is not significant, use observed increase/decrease rather than statistically significant improvement.
"""
(RESULT_DIR / 'manuscript_interpretation_notes.md').write_text(
    manuscript_notes,
    encoding='utf-8',
)

# Close source ZIP handles after every data-dependent stage is complete.
for archive in ZIP_HANDLES.values():
    archive.close()

bundle_base = DRIVE_PROJECT / 'Paper1_Smooth_Corrected_Run_Bundle'
existing_bundle = bundle_base.with_suffix('.zip')
existing_bundle.unlink(missing_ok=True)
bundle_path = shutil.make_archive(
    str(bundle_base),
    'zip',
    root_dir=DRIVE_PROJECT,
    base_dir=RESULT_DIR.name,
)

print('\n' + '=' * 72)
print('PAPER 1 SMOOTH CORRECTED PIPELINE COMPLETED')
print('=' * 72)
print('Frozen evaluation set:', FROZEN_PATH)
print('Final inference results:', FINAL_RESULTS_JSON)
print('Per-sample scores:', SCORES_PATH)
print('Score summary:', RESULT_DIR / 'score_summary.csv')
print('Bootstrap CIs:', RESULT_DIR / 'bootstrap_ci.csv')
print('Paired prompt tests:', RESULT_DIR / 'paired_prompt_comparison.csv')
print('Quality summary:', RESULT_DIR / 'quality_summary.csv')
print('Bundle:', bundle_path)
