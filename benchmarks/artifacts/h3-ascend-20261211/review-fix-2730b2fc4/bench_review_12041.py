"""Private fixed-input PR-head comparison; frozen campaign artifacts stay intact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

import requests

from benchmark_video_response import run_request
from media_quality import compare, create_oracle
from service_adapter import enable_child_reaper, reap_service_children


def generate(protocol, output, endpoint):
    fields = json.loads((protocol / 'request.json').read_text())
    result = run_request(fields, [protocol / 'teapot.png'], output, endpoint, 2400)
    result['e2e_latency_seconds'] = result['e2e_latency_ms'] / 1000
    result['output'] = str(output)
    return result

p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--tag', required=True)
p.add_argument('--resident', type=int, default=0)
p.add_argument('--fused', choices=['0', '1'], default='0')
p.add_argument('--oracle', type=Path)
args = p.parse_args()
root = Path(__file__).resolve().parent
output = root / args.tag
output.mkdir(exist_ok=False)
config = json.loads((root / 'effective-config.json').read_text())
env = dict(os.environ)
env.update(config['environment'])
env['VLLM_OMNI_NPU_FUSED_H3_LAYOUT'] = args.fused
env['PYTHONPATH'] = str(args.source) + ':' + str(root) + ':' + env.get('PYTHONPATH', '')
with socket.socket() as probe:
    probe.bind(('127.0.0.1', 0))
    port = probe.getsockname()[1]
endpoint = f'http://127.0.0.1:{port}'
command = [sys.executable, '-m', 'vllm_omni.entrypoints.cli.main', *config['serve_args'],
           '--dlo-chunk-size-mb', '64', '--dlo-resident-layers', str(args.resident),
           '--host', '127.0.0.1', '--port', str(port)]
record = {'source': str(args.source), 'tag': args.tag, 'resident': args.resident, 'fused': args.fused,
          'endpoint': endpoint, 'command': command, 'samples': [], 'quality': [], 'status': 'running'}
record['source_manifest_sha256'] = hashlib.sha256((args.source / 'source-manifest.json').read_bytes()).hexdigest()
record['benchmark_client_sha256'] = hashlib.sha256((root / 'benchmark_video_response.py').read_bytes()).hexdigest()
enable_child_reaper()
log = (output / 'service.log').open('w')
process = subprocess.Popen(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record['pid'] = process.pid
(output / 'run.json').write_text(json.dumps(record, indent=2))
try:
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'service exited {process.returncode}; see service.log')
        try:
            if requests.get(endpoint + '/health', timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        raise TimeoutError('service readiness')
    for index in range(1):
        result = generate(root, output / f'request-{index}.mp4', endpoint)
        result['phase'] = 'review_fix_smoke'
        record['samples'].append(result)
        if args.oracle is None:
            args.oracle = output / 'oracle'
            create_oracle(Path(result['output']), args.oracle)
        quality = compare(Path(result['output']), args.oracle)
        record['quality'].append(quality)
        (output / 'run.json').write_text(json.dumps(record, indent=2))
        print(json.dumps({'tag': args.tag, 'index': index, 'metrics': result, 'quality': quality}), flush=True)
        if not quality['exact_equal']:
            raise RuntimeError('Decoded video/audio or metadata differs from baseline')
    record['purpose'] = 'P1 allocation-error propagation fix; correctness smoke only'
    record['candidate_commit'] = (root / 'review-12041-head.txt').read_text().strip()
    record['status'] = 'completed'
except BaseException as error:
    record['status'] = 'failed'
    record['error'] = f'{type(error).__name__}: {error}'
    raise
finally:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=20)
    reap_service_children()
    record['cleanup'] = True
    log.close()
    (output / 'run.json').write_text(json.dumps(record, indent=2))
