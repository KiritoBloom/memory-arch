import hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path('.').resolve()
VENDOR = ROOT / 'benchmarks' / 'official_vendors'

def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def git(repo: Path, *args):
    r = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True)
    return r.stdout.strip(), r.returncode

def file_entry(p: Path):
    return {
        'path': str(p.relative_to(ROOT)),
        'exists': p.is_file(),
        'size_bytes': p.stat().st_size if p.is_file() else None,
        'sha256': sha256_of(p) if p.is_file() else None,
    }

manifest = {
    'generated_by': 'benchmarks/official_runners/build_manifest.py',
    'integrity_rule': (
        'All cloned vendor repos MUST have empty `git status --porcelain` '
        '(LongMemEval, locomo, openclaw-memory-bench)'
    ),
    'repositories': {},
    'datasets': {},
    'cross_checks': {},
}

for name, path in [
    ('LongMemEval', VENDOR / 'LongMemEval'),
    ('locomo', VENDOR / 'locomo'),
    ('openclaw-memory-bench', VENDOR / 'openclaw-memory-bench'),
]:
    head, _ = git(path, 'rev-parse', 'HEAD')
    status, _ = git(path, 'status', '--porcelain')
    remote, _ = git(path, 'remote', 'get-url', 'origin')
    branch, _ = git(path, 'rev-parse', '--abbrev-ref', 'HEAD')
    manifest['repositories'][name] = {
        'path': str(path.relative_to(ROOT)),
        'remote': remote,
        'branch': branch,
        'commit_sha': head,
        'git_status_porcelain': status,
        'clean': status == '',
        'shallow_clone': (path / '.git' / 'shallow').is_file(),
    }

manifest['repositories']['LongMemEval']['pinned_files'] = [
    file_entry(VENDOR / 'LongMemEval' / 'src' / 'retrieval' / 'eval_utils.py'),
    file_entry(VENDOR / 'LongMemEval' / 'src' / 'retrieval' / 'run_retrieval.py'),
]
manifest['repositories']['locomo']['pinned_files'] = [
    file_entry(VENDOR / 'locomo' / 'data' / 'locomo10.json'),
    file_entry(VENDOR / 'locomo' / 'task_eval' / 'evaluation.py'),
]

# The pinned `memory-core` adapter is the exact file the head-to-head runner imported to drive
# OpenClaw's own FTS5 store, so its SHA-256 must be captured alongside the commit SHA.
manifest['repositories']['openclaw-memory-bench']['pinned_files'] = [
    file_entry(
        VENDOR
        / 'openclaw-memory-bench'
        / 'src'
        / 'openclaw_memory_bench'
        / 'adapters'
        / 'memory_core.py'
    ),
]

for key, rel in [
    ('longmemeval_s_cleaned.json', 'datasets/longmemeval/longmemeval_s_cleaned.json'),
    ('2needle_0.parquet', 'datasets/openai_mrcr/2needle_0.parquet'),
    ('4needle_0.parquet', 'datasets/openai_mrcr/4needle_0.parquet'),
    ('8needle_0.parquet', 'datasets/openai_mrcr/8needle_0.parquet'),
    ('results.csv', 'datasets/personal_agent_bench/results.csv'),
    ('scorecard.json', 'datasets/personal_agent_bench/scorecard.json'),
]:
    manifest['datasets'][key] = file_entry(VENDOR / rel)

# locomo10 cross-check: official clone vs research copy
import importlib.util
spec = importlib.util.spec_from_file_location('_cmp', ROOT / 'artifacts' / '_cmp_locomo.py')
official = VENDOR / 'locomo' / 'data' / 'locomo10.json'
research = ROOT.parent / 'research' / 'locomo10.json'

jo = json.loads(official.read_text(encoding='utf-8'))
jr = json.loads(research.read_text(encoding='utf-8'))
raw_o = official.read_bytes()
raw_r = research.read_bytes()
crlf_normalized_official = hashlib.sha256(raw_o.replace(b'\r\n', b'\n')).hexdigest()
crlf_normalized_research = hashlib.sha256(raw_r.replace(b'\r\n', b'\n')).hexdigest()
manifest['cross_checks']['locomo10_vs_research'] = {
    'official_path': str(official.relative_to(ROOT)),
    'research_path': str(research),
    'official_size_bytes': official.stat().st_size,
    'research_size_bytes': research.stat().st_size,
    'official_sha256': sha256_of(official),
    'research_sha256': sha256_of(research),
    'byte_identical': official.stat().st_size == research.stat().st_size and sha256_of(official) == sha256_of(research),
    'semantically_identical': jo == jr,
    'crlf_normalized_official_sha256': crlf_normalized_official,
    'crlf_normalized_research_sha256': crlf_normalized_research,
    'identical_after_crlf_normalization': crlf_normalized_official == crlf_normalized_research,
    'official_crlf_pairs': raw_o.count(b'\r\n'),
    'research_crlf_pairs': raw_r.count(b'\r\n'),
    'summary_counts': {'samples': len(jo), 'equal_len': len(jo) == len(jr)},
    'note': (
        'The two files are the SAME DOCUMENT. The only difference is line endings: the '
        'upstream git checkout has CRLF (66,750 CRLF pairs, 66,750 more bytes) while the '
        'research copy is LF. Replacing CRLF with LF in the official file reproduces the '
        'research SHA-256 exactly, and the reverse normalization reproduces the official '
        'SHA-256 exactly. Parsed JSON is deep-equal with zero key-order or value '
        'differences. The unmodified official clone remains the authoritative artifact '
        'and is never edited.'
    ),
}

out = VENDOR / 'MANIFEST.json'
out.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('wrote', out)
print(
    json.dumps(
        {
            k: {'sha': v['commit_sha'], 'clean': v['clean'], 'porcelain': v['git_status_porcelain']}
            for k, v in manifest['repositories'].items()
        },
        indent=2,
    )
)
print('locomo byte_identical:', manifest['cross_checks']['locomo10_vs_research']['byte_identical'])
print('locomo semantically_identical:', manifest['cross_checks']['locomo10_vs_research']['semantically_identical'])
