"""Export completed, separate memory measurements with exact parity checks."""
import hashlib
import json
from pathlib import Path
import tarfile

root = Path('/experiment/pr-20261211')
tags = ['memory-base-01', 'memory-off-01', 'memory-layout-01', 'memory-resident16-01']
expected = {
    'memory-base-01': ('b2c19c8e2260868f64244d19975cbbb4c7d9c624', 'base-b2c19c8e2', '0', 0),
    'memory-off-01': ('e3ee92c7399306a44b6dd53bd6b41eb9812b80dd', 'head-e3ee92c73', '0', 0),
    'memory-layout-01': ('e3ee92c7399306a44b6dd53bd6b41eb9812b80dd', 'head-e3ee92c73', '1', 0),
    'memory-resident16-01': ('e3ee92c7399306a44b6dd53bd6b41eb9812b80dd', 'head-e3ee92c73', '1', 16),
}
baseline = json.loads((root / 'base-03/run.json').read_text())['samples'][0]['decoded']
frozen = json.loads((root / 'frozen-oracle-metadata.json').read_text())
manifest_hash = hashlib.sha256((root / 'checkpoint-manifest-v2.json').read_bytes()).hexdigest()
probe_hash = hashlib.sha256((root / 'h3_memory_probe.py').read_bytes()).hexdigest()
client_hash = hashlib.sha256((root / 'benchmark_video_response.py').read_bytes()).hexdigest()
rows = []
exported = []
for tag in tags:
    directory = root / tag
    record = json.loads((directory / 'run.json').read_text())
    commit, source_name, fused, residents = expected[tag]
    assert Path(record['source']).name == source_name and record['tag'] == tag
    assert record['fused'] == fused and record['resident'] == residents
    assert record['command'][record['command'].index('--dlo-resident-layers') + 1] == str(residents)
    source = Path(record['source'])
    assert hashlib.sha256((source / 'source-manifest.json').read_bytes()).hexdigest() == record['source_manifest_sha256']
    assert record['status'] == 'completed' and record['cleanup'], tag
    assert record['checkpoint_manifest_sha256'] == manifest_hash, tag
    assert record['memory_probe_sha256'] == probe_hash, tag
    assert record['benchmark_client_sha256'] == client_hash, tag
    assert len(record['samples']) == len(record['quality']) == 3, tag
    assert all(s['decoded'] == baseline for s in record['samples']), tag
    assert all(q['exact_equal'] and q['video_sha256'] == frozen['video_sha256']
               and q['audio_sha256'] == frozen['audio_sha256'] for q in record['quality']), tag
    for sample in record['samples']:
        assert hashlib.sha256(Path(sample['output']).read_bytes()).hexdigest() == sample['mp4_sha256'], tag
    memory = record['memory_records']
    assert len(memory) == 24
    assert all(x['source_commit'] == commit and x['arm'] == tag for x in memory)
    assert {(x['rank'], x['request_index']) for x in memory} == {(r, i) for r in range(8) for i in range(3)}, tag
    measured = sorted((x for x in memory if x['request_index'] == 2), key=lambda x:x['rank'])
    assert len(measured) == 8 and {x['device'] for x in measured} == set(range(8))
    for item in measured:
        assert item['phase'] == 'memory_measurement' and item['peak_allocated_bytes'] > 0
        assert item['peak_reserved_bytes'] >= item['peak_allocated_bytes']
        assert item['peak_allocated_bytes'] >= max(item['before']['allocated_bytes'], item['after_allocated_bytes'])
        assert item['peak_reserved_bytes'] >= max(item['before']['reserved_bytes'], item['after_reserved_bytes'])
        assert record['samples'][2]['start_epoch'] <= item['start_epoch'] <= item['end_epoch'] <= record['samples'][2]['end_epoch']
    rows.append({'arm':tag, 'rank_count':8, 'warmup_count':2, 'profiled_requests':1,
                 'peak_allocated_bytes':max(x['peak_allocated_bytes'] for x in measured),
                 'peak_reserved_bytes':max(x['peak_reserved_bytes'] for x in measured),
                 'per_rank':measured,'exact_match':True,'checkpoint_manifest_sha256':manifest_hash})
    exported.extend(directory / name for name in ('run.json','service.log','request-2.mp4'))
    exported.extend(sorted((directory / 'memory').glob('*.json')))

(root / 'memory-comparison.json').write_text(json.dumps(rows,indent=2))
table = ['| Arm | Maximum per-rank peak allocated (GiB) | Maximum per-rank peak reserved (GiB) |',
         '| --- | ---: | ---: |']
for row in rows:
    table.append(f"| {row['arm']} | {row['peak_allocated_bytes']/2**30:.3f} | {row['peak_reserved_bytes']/2**30:.3f} |")
(root / 'memory-table.md').write_text('\n'.join(table)+'\n')
exported.extend(root / name for name in ('memory-comparison.json','memory-table.md','checkpoint-manifest-v2.json','h3_memory_probe.py','export_memory.py'))
with tarfile.open(root / 'memory-public.tar.gz','w:gz') as archive:
    for path in exported:
        relative = str(path.relative_to(root))
        if path.name == 'checkpoint-manifest-v2.json':
            relative = 'protocol/checkpoint-manifest.json'
        elif path.name == 'h3_memory_probe.py':
            relative = 'protocol/h3_memory_probe.py'
        elif path.name == 'export_memory.py':
            relative = 'protocol/export_memory.py'
        archive.add(path,arcname=relative)
print('\n'.join(table),flush=True)
