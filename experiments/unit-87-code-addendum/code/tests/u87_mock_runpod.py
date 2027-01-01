"""A fake RunPod for Unit 87's tests and the end-to-end dry run.
It implements the seven calls of u87_provider.AcceleratorProvider in memory, answers the runner's own
instance scripts (MAKE_ATTEMPT, LAUNCH, POLL, DELETE and 'true') by their identity rather than running a shell, and
holds each pod's files in a dictionary. No network, no key, no shell.

Jobs. LAUNCH starts a fake job: the behaviour the test gives (a callable taking a FakeJob and returning a
JobOutcome) says how long it runs, how it ends and what it writes under out/. When the pod's clock passes its end,
POLL writes what u87_pod_job.py writes (state/DONE of schema u87-pod-job-done/1, state/outputs-manifest.json of
schema u87-outputs/1, the two logs) and answers DONE; where the launch names an environment, DONE says
it was checked, as the wrapper's does. With local_exec=True a job instead runs the real wrapper, u87_pod_job.py, with a
real Python on this machine (the one the launch names by an absolute path, else this process's) in a temporary folder
standing for the volume (real time).

The failure modes the registered text names or implies, each a fault the test sets (faults[...] = count or
seconds), each counted down as it fires:
  no_card          create raises CapacityUnavailable: no card of the kind could be had (line 246; E1327 q. 21)
  balance_short    create raises ProviderRefusal with status 402: the prepaid balance is short (line 295)
  lose_pod_after   the pod vanishes this many seconds after its job is launched: a pod lost (line 256)
  timeout          the job never ends: the runner's deadline ends it (lines 256, 250)
  rate_limit       this many run calls answer 429 (transient), as RunPod's per-user windows do
  cut_download     this many downloads are cut short (a transfer error, transient)
  wrapper_dies     the wrapper dies without DONE
  hang_terminate   terminate leaves the pod listed this many times

Pods are never touched when a runner's session ends, so an adoption test ends a session without its finish (the
author's machine stopping) and opens another runner on the same journal and the same fake.

17 December 2026. Standard library only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import u87_runner as runner_mod                                                          # noqa: E402
from u87_provider import (EXITED, RUNNING, STARTING, TERMINATED, AcceleratorProvider, CapacityUnavailable,  # noqa: E402
                          InstanceGone, InstanceRequest, InstanceState, ProviderError, ProviderRefusal, RunResult,
                          TransferError)

A5000 = 'NVIDIA RTX A5000'
A40 = 'NVIDIA A40'
PRICES = {A5000: 270_000, A40: 590_000}          # millionths of a dollar an hour (line 246)


@dataclasses.dataclass
class FakeJob:
    instance_id: str
    attempt_dir: str
    command: Tuple[str, ...]
    env: Dict[str, str]
    inputs: Dict[str, bytes]           # rel under in/: bytes
    launched_at: float


@dataclasses.dataclass
class JobOutcome:
    seconds: float = 600.0
    exit_code: int = 0
    outputs: Dict[str, bytes] = dataclasses.field(default_factory=dict)
    stdout: bytes = b'ok\n'
    stderr: bytes = b''
    status: str = 'exited'             # u87_pod_job's statuses: exited, timeout, stopped, refused-inputs, ...


def counts_output(kind: str, tokens: int) -> Dict[str, bytes]:
    """The out/COUNTS.json a job writes for the runner (u87_runner.COUNTS_NAME)."""
    return {'COUNTS.json': json.dumps({'schema': 'u87-counts/1', 'kind': kind, 'tokens': tokens},
                                      sort_keys=True).encode('utf-8')}


def default_behaviour(job: FakeJob) -> JobOutcome:
    """Completes in ten minutes; reports one million training tokens unless U87_FAKE_TOKENS names another count."""
    kind = job.env.get('U87_FAKE_KIND', 'training')
    tokens = int(job.env.get('U87_FAKE_TOKENS', '1000000'))
    return JobOutcome(outputs=counts_output(kind, tokens))


@dataclasses.dataclass
class _Pod:
    iid: str
    name: str
    card: str
    image: str
    data_centre: Optional[str]
    volumes: Tuple[Tuple[str, str], ...]
    created_at: float
    status: str = STARTING
    files: Dict[str, bytes] = dataclasses.field(default_factory=dict)
    dirs: Dict[str, str] = dataclasses.field(default_factory=dict)      # attempt dir: owner nonce
    jobs: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)
    terminate_asks: int = 0
    proc: Dict[str, Any] = dataclasses.field(default_factory=dict)


class FakeRunPod(AcceleratorProvider):
    """In-memory RunPod. One instance per create; the volume's files are shared by every pod that mounts it."""

    name = 'runpod'
    key_env_name = 'U87_FAKE_RUNPOD_KEY'
    required_cloud = 'SECURE'

    def __init__(self, clock: Any, behaviour: Callable[[FakeJob], JobOutcome] = default_behaviour,
                 start_seconds: float = 30.0, prices: Optional[Mapping[str, int]] = None,
                 local_exec: bool = False) -> None:
        self.clock = clock
        self.behaviour = behaviour
        self.start_seconds = start_seconds
        self.prices = dict(PRICES if prices is None else prices)
        self.faults: Dict[str, float] = {}
        self.pods: Dict[str, _Pod] = {}
        self.gone: Dict[str, _Pod] = {}
        self.volume: Dict[str, bytes] = {}           # files under a mounted volume, by path
        self.calls: List[Tuple[str, Any]] = []
        self.requests: List[InstanceRequest] = []    # every create request, as the runner sent it
        self.environment_refused = 0                 # this many launches whose environment check refuses
        self.local_exec = local_exec
        self._root = tempfile.mkdtemp(prefix='u87-fake-volume-') if local_exec else ''
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ faults

    def _fire(self, name: str) -> bool:
        n = self.faults.get(name, 0)
        if n and n > 0:
            self.faults[name] = n - 1
            return True
        return False

    def secret_values(self) -> List[str]:
        return []

    # ------------------------------------------------------------------ the seven calls

    def create(self, request: InstanceRequest) -> InstanceState:
        with self._lock:
            self.calls.append(('create', request.name))
            self.requests.append(request)
            if self._fire('no_card'):
                raise CapacityUnavailable(f'no {request.card} is available now', transient=True, status=500,
                                          code='no-capacity')
            if self._fire('balance_short'):
                raise ProviderRefusal('the account balance is too low for this pod', status=402, code='balance')
            if request.card not in self.prices:
                raise ProviderRefusal(f'unknown card {request.card}', status=400)
            iid = 'pod' + secrets.token_hex(6)
            vols = ((request.volume_id, request.volume_mount),) if request.volume_id else ()
            pod = _Pod(iid, request.name, request.card, request.image, request.data_centre, vols,
                       self.clock.monotonic())
            self.pods[iid] = pod
            return self._state(pod)

    def get(self, instance_id: str) -> Optional[InstanceState]:
        with self._lock:
            pod = self._live(instance_id)
            return None if pod is None else self._state(pod)

    def list_instances(self) -> List[InstanceState]:
        with self._lock:
            out = []
            for iid in list(self.pods):
                pod = self._live(iid)
                if pod is not None:
                    out.append(self._state(pod))
            return out

    def terminate(self, instance_id: str) -> None:
        with self._lock:
            self.calls.append(('terminate', instance_id))
            pod = self.pods.get(instance_id)
            if pod is None:
                return
            if self._fire('hang_terminate'):
                return
            pod.status = TERMINATED
            self.gone[instance_id] = self.pods.pop(instance_id)
            for proc in pod.proc.values():
                if proc.poll() is None:
                    proc.kill()

    def run(self, instance_id: str, argv: Sequence[str], env: Optional[Mapping[str, str]] = None,
            timeout_seconds: int = 20) -> RunResult:
        with self._lock:
            pod = self._live(instance_id)
            if pod is None:
                raise InstanceGone(f'pod {instance_id} not found', status=404)
            if pod.status != RUNNING:
                raise ProviderError(f'pod {instance_id} is {pod.status}', transient=True, status=409)
            if self._fire('rate_limit'):
                raise ProviderError('rate limited', transient=True, status=429)
            argv = list(argv)
            self.calls.append(('run', argv[:3] if argv[:2] == ['sh', '-c'] else argv[:1]))
            if argv == ['true']:
                return _ok('')
            if len(argv) < 4 or argv[:2] != ['sh', '-c']:
                return RunResult(127, '', 'not a script the fake knows', False, False, 1)
            script, args = argv[2], argv[4:]
            if script == runner_mod.MAKE_ATTEMPT:
                return self._make_attempt(pod, args[0], args[1])
            if script == runner_mod.LAUNCH:
                return self._launch(pod, args, dict(env or {}))
            if script == runner_mod.POLL:
                return self._poll(pod, args[0])
            if script == runner_mod.DELETE:
                return self._delete(pod, args[0], args[1:])
            return RunResult(127, '', 'not a script the fake knows', False, False, 1)

    def upload_file(self, instance_id: str, local_path: str, remote_path: str, sha256: str,
                    deadline: float) -> None:
        with self._lock:
            pod = self._live(instance_id)
            if pod is None:
                raise InstanceGone(f'pod {instance_id} not found', status=404)
            with open(local_path, 'rb') as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != sha256:
                raise TransferError(f'{local_path} is not the file named by its SHA-256')
            self._put(pod, remote_path, data)

    def download_file(self, instance_id: str, remote_path: str, local_path: str, sha256: Optional[str],
                      size: Optional[int], deadline: float, max_bytes: int) -> Tuple[str, int]:
        with self._lock:
            pod = self._live(instance_id)
            if pod is None:
                raise InstanceGone(f'pod {instance_id} not found', status=404)
            if self._fire('cut_download'):
                raise TransferError(f'{remote_path} was cut short', transient=False)
            data = self._read(pod, remote_path)
            if data is None:
                raise TransferError(f'{remote_path} could not be described', transient=False)
            got = hashlib.sha256(data).hexdigest()
            if sha256 is not None and got != sha256:
                raise TransferError(f'{remote_path} on the instance has SHA-256 {got}, not {sha256}')
            if size is not None and size != len(data):
                raise TransferError(f'{remote_path} on the instance has {len(data)} bytes, not {size}')
            if len(data) > max_bytes:
                raise TransferError(f'{remote_path} has {len(data)} bytes, above the {max_bytes} allowed')
            if os.path.lexists(local_path):
                raise TransferError(f'{local_path} exists already; a download never replaces a file')
            fd = os.open(local_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
            return got, len(data)

    # ------------------------------------------------------------------ the pod's life

    def _live(self, iid: str) -> Optional[_Pod]:
        pod = self.pods.get(iid)
        if pod is None:
            return None
        now = self.clock.monotonic()
        if pod.status == STARTING and now - pod.created_at >= self.start_seconds:
            pod.status = RUNNING
        lose = self.faults.get('lose_pod_after')
        if lose:
            for job in pod.jobs.values():
                if now - job['launched_at'] >= lose:
                    self.faults['lose_pod_after'] = 0
                    pod.status = TERMINATED
                    self.gone[iid] = self.pods.pop(iid)
                    return None
        return pod

    def _state(self, pod: _Pod) -> InstanceState:
        return InstanceState(instance_id=pod.iid, name=pod.name, status=pod.status, raw_status=pod.status.upper(),
                             cost_micro_per_hour=self.prices[pod.card], card=pod.card, card_count=1, cloud='SECURE',
                             image=pod.image, data_centre=pod.data_centre, volumes=pod.volumes)

    def _on_volume(self, pod: _Pod, path: str) -> bool:
        return any(path == m or path.startswith(m + '/') for _, m in pod.volumes)

    def _put(self, pod: _Pod, path: str, data: bytes) -> None:
        if self.local_exec:
            local = self._local(path)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            with open(local, 'wb') as f:
                f.write(data)
        elif self._on_volume(pod, path):
            self.volume[path] = data
        else:
            pod.files[path] = data

    def _read(self, pod: _Pod, path: str) -> Optional[bytes]:
        if self.local_exec:
            local = self._local(path)
            if not os.path.isfile(local):
                return None
            with open(local, 'rb') as f:
                return f.read()
        return (self.volume if self._on_volume(pod, path) else pod.files).get(path)

    def _local(self, path: str) -> str:
        return os.path.join(self._root, path.lstrip('/'))

    def _make_attempt(self, pod: _Pod, a: str, nonce: str) -> RunResult:
        owner = pod.dirs.get(a)
        if owner is None:
            pod.dirs[a] = nonce
            if self.local_exec:
                for sub in ('in', 'out', 'state'):
                    os.makedirs(self._local(f'{a}/{sub}'), exist_ok=True)
            return _ok('MADE\n')
        return _ok('MADE\n' if owner == nonce else 'EXISTS\n')

    def _launch(self, pod: _Pod, args: List[str], env: Dict[str, str]) -> RunResult:
        a = args[0]
        if a in pod.jobs:
            return _ok('ALREADY\n')
        cut = args.index('--')
        command, options = tuple(args[cut + 1:]), args[:cut]
        folder = options[options.index('--environment') + 1] if '--environment' in options else None
        job = dict(launched_at=self.clock.monotonic(), command=command, env=env, done=False, environment=folder)
        pod.jobs[a] = job
        if self.local_exec:
            wrapper = args[2]
            python = args[1] if os.path.isabs(args[1]) else sys.executable
            proc = subprocess.Popen([python, self._local(wrapper)] + [self._map(x, pod) for x in args[3:]],
                                    cwd=self._local(a), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, env=dict(os.environ, **env), start_new_session=True)
            pod.proc[a] = proc
            return _ok('LAUNCHED\n')
        if folder is not None and self.environment_refused:
            self.environment_refused -= 1
            job['refused'], job['outcome'] = True, JobOutcome(seconds=1, status='refused-environment')
            return _ok('LAUNCHED\n')
        prefix = f'{a}/in/'
        inputs = {p[len(prefix):]: d for p, d in list(pod.files.items()) + list(self.volume.items())
                  if p.startswith(prefix)}
        job['outcome'] = self.behaviour(FakeJob(pod.iid, a, command, env, inputs, job['launched_at']))
        if self._fire('timeout'):
            job['outcome'].seconds = float('inf')
        if self._fire('wrapper_dies'):
            job['dies'] = True
        return _ok('LAUNCHED\n')

    def _map(self, arg: str, pod: _Pod) -> str:
        """A path on the pod's volume, mapped to the folder standing for it; anything else (the job's own Python
        among them) is left as it is."""
        return self._local(arg) if any(arg == m or arg.startswith(m + '/') for _, m in pod.volumes) else arg

    def _poll(self, pod: _Pod, a: str) -> RunResult:
        job = pod.jobs.get(a)
        if job is None:
            return _ok('NOPID\n')
        if self.local_exec:
            if os.path.isfile(self._local(f'{a}/state/DONE')):
                return _ok('DONE\n')
            proc = pod.proc[a]
            return _ok('RUNNING\n' if proc.poll() is None else 'DEAD\n')
        if job['done']:
            return _ok('DONE\n')
        if job.get('dies'):
            return _ok('DEAD\n')
        outcome: JobOutcome = job['outcome']
        if self.clock.monotonic() - job['launched_at'] < outcome.seconds:
            return _ok('RUNNING\n')
        self._write_done(pod, a, outcome, job)
        job['done'] = True
        return _ok('DONE\n')

    def _write_done(self, pod: _Pod, a: str, outcome: JobOutcome, job: Mapping[str, Any]) -> None:
        if job.get('refused'):                       # the wrapper ends before the job: no outputs, no logs, no exit
            self._put(pod, f'{a}/state/DONE', json.dumps(
                {'schema': 'u87-pod-job-done/1', 'status': outcome.status, 'exit_code': None,
                 'detail': 'the installed files are not the receipt\'s (made up)',
                 'environment': {'verdict': 'REFUSED'}}).encode('utf-8'))
            return
        listed = []
        for rel, data in sorted(outcome.outputs.items()):
            self._put(pod, f'{a}/out/{rel}', data)
            listed.append({'path': rel, 'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data)})
        manifest = (json.dumps({'schema': 'u87-outputs/1', 'files': listed, 'refused': []}, sort_keys=True,
                               indent=1) + '\n').encode('utf-8')
        self._put(pod, f'{a}/state/outputs-manifest.json', manifest)
        self._put(pod, f'{a}/state/job.out', outcome.stdout)
        self._put(pod, f'{a}/state/job.err', outcome.stderr)
        done = {'schema': 'u87-pod-job-done/1', 'status': outcome.status, 'exit_code': outcome.exit_code,
                'signal': None, 'outputs_manifest_sha256': hashlib.sha256(manifest).hexdigest(),
                'outputs': len(listed), 'refused_outputs': [],
                'job_out_sha256': hashlib.sha256(outcome.stdout).hexdigest(), 'job_out_size': len(outcome.stdout),
                'job_err_sha256': hashlib.sha256(outcome.stderr).hexdigest(), 'job_err_size': len(outcome.stderr)}
        if job.get('environment'):
            done['environment'] = {'verdict': 'PASS', 'folder': job['environment'], 'seconds': 2.5}
        self._put(pod, f'{a}/state/DONE', (json.dumps(done, sort_keys=True, indent=1) + '\n').encode('utf-8'))

    def _delete(self, pod: _Pod, root: str, paths: List[str]) -> RunResult:
        lines = []
        for p in paths:
            if not p.startswith(root + '/'):
                lines.append(f'refused {p}')
                continue
            store = self.volume if self._on_volume(pod, p) else pod.files
            for k in [k for k in store if k == p or k.startswith(p + '/')]:
                del store[k]
            lines.append(f'gone {p}')
        return _ok('\n'.join(lines) + '\n')

    # ------------------------------------------------------------------ for tests

    def put_volume(self, path: str, data: bytes) -> None:
        self.volume[path] = data

    def drop_session(self) -> None:
        """The author's machine stops: nothing here changes; pods keep running and jobs keep their clocks."""


def _ok(stdout: str) -> RunResult:
    return RunResult(0, stdout, '', False, False, 5)
