"""Serial persistent API around the unchanged V3 worker protocol. Python 3.10+.
One service instance per allocated GPU; no model imports in the host process.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

CORE = Path(__file__).resolve().parent / 'core'
KEYS = {'countgd_repo','countgd_checkpoint','bert_dir','cycle_source','cycle_model','samtok_aux','detector_python','verifier_python'}
MANIFEST_SHA = '3e8e29fe0f62deccf6002045228a55f72527fe766e097913083ee6229b637ba3'
POLICIES = ('v3','global','wc','combined')


def _sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def _write(p, obj):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def verify_core():
    manifest = CORE / 'SHA256SUMS'
    if _sha(manifest) != MANIFEST_SHA:
        raise RuntimeError('FINAL_MANIFEST_CHANGED')
    for line in manifest.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        if _sha(CORE / name) != h:
            raise RuntimeError('FINAL_SOURCE_CHANGED ' + name)


class _Worker:
    def __init__(self, stage, exe, env):
        self.stage = stage
        self.proc = subprocess.Popen(
            [exe, '-B', '-u', '-m', 'fqie.resident_worker', stage],
            cwd=CORE, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, encoding='utf-8', bufsize=1)

    def call(self, work):
        t = time.monotonic()
        self.proc.stdin.write(json.dumps({'work': str(work)}) + '\n')
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.startswith('RESIDENT_REPLY '):
                z = json.loads(line[len('RESIDENT_REPLY '):])
                if z['stage'] != self.stage or z['work'] != str(work):
                    raise RuntimeError('WORKER_REPLY_MISMATCH')
                return {**z, 'parent_wall_seconds': time.monotonic() - t}
            print(line, end='', flush=True)
        raise RuntimeError(f'RESIDENT_WORKER_FAILED {self.stage}: exit={self.proc.wait()}')

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write('{"stop":true}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.kill()
                    self.proc.wait()
        finally:
            self.proc.stdin.close()
            self.proc.stdout.close()


class PersistentFQIE:
    """Create once, start with a nonempty warmup, predict repeatedly, close on shutdown.

    Only FQIE/P3 batched V3. Do not use for JIER/P4. Batch size schedules all
    queries and never truncates them. A failed worker invalidates the session;
    restart explicitly. Work directories contain private raw evidence, not GT.
    """
    def __init__(self, config, work_root, *, verifier_pythonpath=None, batch_size=8, policy="v3"):
        if policy not in POLICIES:
            raise ValueError("Invalid final policy")
        self._policy=policy
        verify_core()
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        p = Path(config).expanduser().resolve()
        z = _read(p)
        if set(z) != KEYS or not all(isinstance(v, str) and v for v in z.values()):
            raise ValueError('Invalid local config; see core/configs/local.example.json')
        self._local = {k: os.path.abspath(p.parent / Path(v).expanduser()) for k,v in z.items()}
        for k,v in self._local.items():
            if not Path(v).exists():
                raise FileNotFoundError(f'{k}: {v}')
        dep = verifier_pythonpath or os.environ.get('FQIE_VERIFIER_PYTHONPATH')
        if not dep:
            raise ValueError('Provide the exact FQIEPP_RUNTIME_DEPS path (FQIE_VERIFIER_PYTHONPATH)')
        deps = [str(Path(x).expanduser().resolve()) for x in str(dep).split(os.pathsep)]
        if not all(Path(x).is_dir() for x in deps):
            raise FileNotFoundError('Invalid verifier_pythonpath')
        self._root = Path(work_root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                         PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
                         FQIE_BATCH_SIZE=str(batch_size), PYTHONPATH=os.pathsep.join([*deps, str(CORE)]))
        self._denv = dict(self._env, PYTHONPATH=str(CORE))
        self._batch = batch_size
        self._lock = threading.RLock()
        self._workers = {}
        self._state = 'new'

    @property
    def ready(self):
        return self._state == 'ready'

    def _request(self, image, query, warmup=False):
        image = Path(image).expanduser().resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        if not isinstance(query, str) or not query.strip() or len(query)>160 or any(c in query for c in '\r\n'):
            raise ValueError('Provide a nonempty category (1–160 characters; no line breaks)')
        # Snapshot bytes, never resize/recompress. Fresh work dir per invocation.
        work = Path(tempfile.mkdtemp(prefix='startup_' if warmup else 'request_', dir=self._root))
        snapshot = work / ('input' + image.suffix)
        shutil.copyfile(image, snapshot)
        job = {'local': self._local, 'image': str(snapshot), 'image_sha256': _sha(snapshot),
               'query':query, 'method':'fqie','arm':'batched','identity_mode':'pairwise','final_policy':self._policy}
        _write(work/'job.json',job)
        t = time.monotonic()
        timings = {stage: worker.call(work) for stage,worker in self._workers.items()}
        result = _read(work/'result.json')
        pool = _read(work/'pool.json')
        if result['count'] != len(result['instances']):
            raise RuntimeError('COUNT_INVALID')
        out = {**result, 'schema':'fqie-v3-live-v1' if self._policy=='v3' else 'fqie-final-rc1-live-v1', 'method':'fqie', 'arm':'batched', 'final_policy':self._policy,
               'origin':'fresh-neural-inference', 'query':query,'image_sha256':job['image_sha256'],
               'pool':pool,'native_count':sum(c['role']=='baseline' for c in pool),
               'work_dir':str(work),'warmup':warmup,'batch_size':self._batch,
               'request_wall_seconds':time.monotonic()-t,'stages':timings,
               'encode_profile':_read(work/'encode_profile.json'),
               'verify_profile':_read(work/'verify_profile.json')}
        _write(work/'live_result.json',out)
        return out

    def start(self, image, query):
        """Run once BEFORE accepting requests; report actual cold startup profile."""
        with self._lock:
            if self._state != 'new':
                raise RuntimeError('Session already started or closed')
            t = time.monotonic()
            try:
                for stage, exe, env in [('detect',self._local['detector_python'],self._denv),
                                        ('encode',self._local['verifier_python'],self._env),
                                        ('verify',self._local['verifier_python'],self._env)]:
                    self._workers[stage] = _Worker(stage,exe,env)
                z = self._request(image,query,warmup=True)
                if z['encode_profile']['candidates'] == 0 or z['verify_profile']['generation']['calls'] == 0:
                    raise RuntimeError('WARMUP_EMPTY: choose an image/query with candidates to initialize all models')
                self._state = 'ready'
                z['startup_wall_seconds'] = time.monotonic()-t
                _write(Path(z['work_dir'])/'startup_profile.json', {'startup_wall_seconds':z['startup_wall_seconds']})
                return z
            except BaseException:
                self.close()
                raise

    def predict(self, image, query):
        with self._lock:
            if not self.ready:
                raise RuntimeError('Session not ready; call start once with a nonempty warmup')
            try:
                return self._request(image,query)
            except BaseException:
                self.close()
                raise

    def close(self):
        with self._lock:
            self._state = 'closed'
            errors=[]
            for w in reversed(list(self._workers.values())):
                try: w.close()
                except Exception as exc: errors.append(str(exc))
            self._workers.clear()
            if errors:
                print('WORKER_CLOSE_WARN', '; '.join(errors), flush=True)

    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
