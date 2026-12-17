#!/usr/bin/env python3
"""Unit 87's run-time deposits: the seed commitment, the frozen recipe, any dated repair file, the hand audit's
commitment and the run's records, each placed by the deposit rule and read back by its SHA-256 before the run goes on
(u87-deposit 1.0).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written by pass u87-pass-j (T2-research, 17 December 2026) to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", and BUILD-PLAN.md sections 1 (functions
10, 20, 31 and 34) and 4. Standard library only. It holds no key, writes nothing to OSF or Zenodo itself, and reads
them only through their public interfaces without a key.

What the registered text requires of it, and where:
  line 223  "The seed commitment, deposited on the public component before any training"
  line 196  "Its recipe is frozen by hash and deposited on the component before any study installation."
  line 291  "each such repair is deposited on the public component before the seed commitment as a dated repair
            file holding the change, the failing case and every changed file's SHA-256 before and after, never as a
            new version of the addendum's manifest"  (repair_file)
  line 277  the addendum's time: "the creation time of the first version of its manifest file, as OSF's public
            interface serves it, or, where the deposit rule ... sends it to Zenodo, the publication time Zenodo's
            public interface serves for that version"  (addendum_from_osf)
  line 411  "Every deposit this text promises on this unit's component ... is made there if it is made by 18 February
            2027, after which OSF makes every component read-only, and otherwise as a new version of this unit's
            record on Zenodo, with its DOI ... a deposit made on Zenodo has as its time of record the publication
            time Zenodo's public interface serves for that version"  (place_for, Depositor)
  line 415  the hand audit's commitment, "a file uploaded to this registration's component, whose upload time the
            registry records, and a commit in the programme's public code repository"  (the file half here)

The route (BUILD-PLAN.md section 4; E1327). A deposit is prepared by the run as a packet in the unit's outbox: the
file itself, its SHA-256 and size, and one row in the programme's approval-row form (eden.osf-approval-row.v2), which
T2-research's existing approval-row route carries to the component under SD-036. The run then reads the component
back through OSF's public interface, without a key, and goes on only when the file stands there at its SHA-256; until
then the run exits waiting (DepositWait), never polling in a loop of its own, and the engine starts it again. Where
the engine binding supplies a direct uploader (an act the author's run makes with his own token by its keychain
label, SD-119), it is called once for the packet before the read-back; nothing else changes.

Readings the text leaves open (FOR-T2-J.md, J9 to J11):
  J9   "By 18 February 2027" is read as the UTC day 18 February 2027 included: a deposit prepared on that day or
       before goes to the OSF component; one prepared later goes to Zenodo.
  J10  A deposit's name is UNIT-87-<KIND>-<YYYY-MM-DD>-<the file's own name>, its date the UTC day it was prepared, so
       a dated repair file carries its date in its name as line 291 asks.
  J11  The time of record is the file's date_created as OSF's public interface serves it for the first version, or
       Zenodo's for the version; both are kept as served.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional

DEPOSIT_VERSION = 'u87-deposit 1.0'
OSF_LAST_DAY = '2027-02-18'                                   # line 411
OSF_API = 'https://api.osf.io/v2/'
ZENODO_API = 'https://zenodo.org/api/'
KINDS = {'seed-commitment': 'SEED-COMMITMENT', 'recipe': 'FROZEN-RECIPE', 'repair': 'REPAIR',
         'audit-commitment': 'AUDIT-COMMITMENT', 'records': 'RECORDS', 'results': 'RESULTS'}
GUID = re.compile(r'^[a-z0-9]{5}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
NAME = re.compile(r'^[A-Za-z0-9._-]{1,200}$')
MAX_PAGES = 50
MAX_BYTES = 8 * 1024 * 1024


class DepositError(Exception):
    """A deposit cannot be prepared or its read-back contradicts it: a person looks."""


class DepositWait(Exception):
    """The deposit is prepared and not yet read back at its SHA-256: the run exits waiting and is started again."""

    def __init__(self, message: str, packet: str) -> None:
        Exception.__init__(self, message)
        self.packet = packet


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def place_for(day: str) -> str:
    """Line 411 with J9: 'osf' for a deposit prepared on or before 18 February 2027 (UTC), else 'zenodo'."""
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', day or ''):
        raise DepositError('a day is YYYY-MM-DD')
    return 'osf' if day <= OSF_LAST_DAY else 'zenodo'


def deposit_name(kind: str, path: str, day: str) -> str:
    """J10: UNIT-87-<KIND>-<day>-<the file's own name>."""
    if kind not in KINDS:
        raise DepositError('%r is not a deposit this text promises' % kind)
    base = os.path.basename(path)
    name = 'UNIT-87-%s-%s-%s' % (KINDS[kind], day, base)
    if not NAME.match(name):
        raise DepositError('%r is not a name a deposit can take' % base)
    return name


# ------------------------------------------------------------------------------------- keyless public reads

def http_get(url: str, timeout: float = 30.0) -> bytes:
    """A keyless GET of OSF's or Zenodo's public interface: no cookie, no key, no redirect, a generic client name."""
    if not (url.startswith(OSF_API) or url.startswith(ZENODO_API)):
        raise DepositError('the read-back reads only the public interfaces of OSF and Zenodo')

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):  # type: ignore[no-untyped-def]
            return None
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={'User-Agent': 'u87-deposit-read-back', 'Accept': 'application/json'})
    with opener.open(req, timeout=timeout) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise DepositError('a public listing above 8 MB is refused')
    return data


def osf_files(guid: str, get: Callable[[str], bytes]) -> List[Dict[str, Any]]:
    """The files at the root of a component's OSF storage, every page followed: name, sha256, date_created, size."""
    if not GUID.match(guid or ''):
        raise DepositError('a component is named by its five-character identifier')
    url: Optional[str] = OSF_API + 'nodes/%s/files/osfstorage/' % guid
    out: List[Dict[str, Any]] = []
    for _ in range(MAX_PAGES):
        if url is None:
            return out
        if not url.startswith(OSF_API):
            raise DepositError('a page of the listing points outside OSF\'s public interface')
        body = json.loads(get(url).decode('utf-8'))
        for item in body.get('data') or []:
            a = item.get('attributes') or {}
            if a.get('kind') != 'file':
                continue
            hashes = (a.get('extra') or {}).get('hashes') or {}
            out.append({'name': a.get('name'), 'sha256': hashes.get('sha256'), 'date_created': a.get('date_created'),
                        'size': a.get('size'), 'id': item.get('id')})
        url = (body.get('links') or {}).get('next')
    raise DepositError('the listing ran past %d pages' % MAX_PAGES)


def addendum_from_osf(guid: str, manifest_name: str, manifest_sha256: str,
                      get: Callable[[str], bytes] = http_get) -> Dict[str, str]:
    """Line 277: the addendum's time, the creation time of the first version of its manifest file as OSF's public
    interface serves it, read only where the file stands at the manifest's SHA-256. Returns {"manifest sha256",
    "time"} in the form u87_draw.seed_step takes."""
    for f in osf_files(guid, get):
        if f['name'] == manifest_name:
            if f['sha256'] != manifest_sha256:
                raise DepositError('the manifest on the component is not the one the run was built from')
            if not f['date_created']:
                raise DepositError('OSF serves no creation time for the manifest')
            return {'manifest sha256': manifest_sha256, 'time': f['date_created']}
    raise DepositError('the component holds no %s' % manifest_name)


def zenodo_file(record_id: str, name: str, get: Callable[[str], bytes]) -> Optional[Dict[str, Any]]:
    """A file of a published Zenodo version, read keyless: its checksum as Zenodo serves it and the version's
    creation time as served (J11). Zenodo's checksums are md5; the packet records the file's md5 beside its SHA-256
    for this comparison."""
    if not re.fullmatch(r'[0-9]{1,12}', record_id or ''):
        raise DepositError('a Zenodo record is named by its number')
    body = json.loads(get(ZENODO_API + 'records/%s' % record_id).decode('utf-8'))
    entries = body.get('files')
    if isinstance(entries, dict):
        entries = entries.get('entries')
        entries = list(entries.values()) if isinstance(entries, dict) else entries
    for f in entries or []:
        if f.get('key') == name:
            return {'checksum': f.get('checksum'), 'size': f.get('size'), 'created': body.get('created')}
    return None


# ------------------------------------------------------------------------------------------------ packets

def approval_row(row: str, guid: str, name: str, size: int, sha256: str, outbox_path: str, reason: str) -> Dict[str, Any]:
    """One row in the programme's approval-row form (eden.osf-approval-row.v2), for T2-research's route (SD-036)."""
    return {'schema': 'eden.osf-approval-row.v2', 'row': row, 'action': 'create', 'guid': guid, 'folder': '/',
            'folder_id': 'storage root', 'folder_create': False, 'name': name, 'bytes': size, 'sha256': sha256,
            'source': outbox_path, 'source_route': {'kind': 'unit-87-run-outbox', 'path': outbox_path},
            'osf_file_before': None, 'reason': reason,
            'authority': ('SD-036, the author\'s standing authority for OSF uploads; the registration zfdjq '
                          '(DOI 10.17605/OSF.IO/ZFDJQ); Unit 87\'s run, a deposit its registered text promises')}


class Depositor(object):
    """Prepares each deposit once, as a packet in the outbox, and reads it back by its SHA-256 before the run goes
    on. Every act is a journal record (deposit-*), so a restarted run finds its packets and receipts."""

    def __init__(self, journal: Any, outbox: str, guid: str, today: Callable[[], str],
                 get: Callable[[str], bytes] = http_get, zenodo_record: Optional[str] = None,
                 uploader: Optional[Callable[[Mapping[str, Any]], None]] = None) -> None:
        if not GUID.match(guid or ''):
            raise DepositError('the unit\'s component is named by its five-character identifier')
        self.j, self.outbox, self.guid, self.today = journal, os.path.abspath(outbox), guid, today
        self.get, self.zenodo_record, self.uploader = get, zenodo_record, uploader
        os.makedirs(self.outbox, exist_ok=True)

    def _events(self, name: str) -> List[Dict[str, Any]]:
        return [r for r in self.j.records() if r.get('event') == name]

    def receipt(self, kind: str, sha256: str) -> Optional[Dict[str, Any]]:
        for r in self._events('deposit-read-back'):
            if r['kind'] == kind and r['sha256'] == sha256:
                return r
        return None

    def packet(self, kind: str, sha256: str) -> Optional[Dict[str, Any]]:
        for r in self._events('deposit-packet'):
            if r['kind'] == kind and r['sha256'] == sha256:
                return r
        return None

    def prepare(self, kind: str, path: str, reason: str) -> Dict[str, Any]:
        """The packet for one file, written once: its copy, REQUEST.json (the approval row) and the journal line."""
        sha = sha256_file(path)
        prior = self.packet(kind, sha)
        if prior is not None:
            return prior
        day = self.today()
        place = place_for(day)
        name = deposit_name(kind, path, day)
        folder = os.path.join(self.outbox, '%s-%s' % (kind, sha[:12]))
        os.makedirs(folder, exist_ok=False)
        copy = os.path.join(folder, name)
        shutil.copyfile(path, copy)
        if sha256_file(copy) != sha:
            raise DepositError('the packet\'s copy of %s is not the file' % os.path.basename(path))
        size = os.path.getsize(copy)
        with open(copy, 'rb') as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        row = approval_row('u87-%s-%s' % (kind, sha[:8]), self.guid, name, size, sha, copy, reason)
        request = {'schema': 'u87-deposit-request/1', 'version': DEPOSIT_VERSION, 'kind': kind, 'place': place,
                   'component': self.guid, 'zenodo record': self.zenodo_record if place == 'zenodo' else None,
                   'name': name, 'sha256': sha, 'md5': md5, 'bytes': size, 'prepared day': day,
                   'approval row': row}
        with open(os.path.join(folder, 'REQUEST.json'), 'x', encoding='ascii') as f:
            f.write(json.dumps(request, sort_keys=True, indent=1, ensure_ascii=True) + '\n')
        rec = self.j.append('deposit-packet', kind=kind, sha256=sha, md5=md5, name=name, place=place, folder=folder,
                            bytes=size, reason=reason[:300])
        if self.uploader is not None:
            self.uploader(request)
            self.j.append('deposit-uploader-called', kind=kind, sha256=sha)
        return rec

    def read_back(self, kind: str, sha256: str) -> Optional[Dict[str, Any]]:
        """The deposit read back by its SHA-256 through the public interface, recorded once; None where it does not
        stand there yet. A file of the deposit's name at another hash is refused (a person looks)."""
        have = self.receipt(kind, sha256)
        if have is not None:
            return have
        pk = self.packet(kind, sha256)
        if pk is None:
            raise DepositError('no packet is prepared for %s %s' % (kind, sha256[:12]))
        if pk['place'] == 'osf':
            for f in osf_files(self.guid, self.get):
                if f['name'] == pk['name']:
                    if f['sha256'] != sha256:
                        raise DepositError('%s stands on the component at another SHA-256' % pk['name'])
                    return self.j.append('deposit-read-back', kind=kind, sha256=sha256, name=pk['name'],
                                         place='osf', time_of_record=f['date_created'], file_id=f['id'])
            return None
        if not self.zenodo_record:
            raise DepositError('after 18 February 2027 a deposit goes to the unit\'s Zenodo record, and none is named')
        f = zenodo_file(self.zenodo_record, pk['name'], self.get)
        if f is None:
            return None
        if f['checksum'] not in ('md5:' + pk['md5'], pk['md5']):
            raise DepositError('%s stands on Zenodo with another checksum' % pk['name'])
        return self.j.append('deposit-read-back', kind=kind, sha256=sha256, name=pk['name'], place='zenodo',
                             time_of_record=f['created'], file_id=self.zenodo_record)

    def deposit(self, kind: str, path: str, reason: str) -> Dict[str, Any]:
        """Prepare (once) and read back; raises DepositWait until the file stands at its SHA-256."""
        pk = self.prepare(kind, path, reason)
        got = self.read_back(kind, pk['sha256'])
        if got is None:
            raise DepositWait('%s is prepared in %s and does not yet stand on the %s at its SHA-256'
                              % (pk['name'], pk['folder'], 'component' if pk['place'] == 'osf' else 'Zenodo record'),
                              pk['folder'])
        return got


# ------------------------------------------------------------------------------------------------ repair files

def repair_file(path: str, change: str, failing_case: str, before: Mapping[str, str], after: Mapping[str, str],
                day: str) -> str:
    """Line 291's dated repair file: the change, the failing case and every changed file's SHA-256 before and after.
    Written once at path; returns its SHA-256."""
    if set(before) != set(after) or not before:
        raise DepositError('a repair names every changed file before and after')
    for h in list(before.values()) + list(after.values()):
        if not HEX64.match(h or ''):
            raise DepositError('a changed file is named by its SHA-256')
    doc = {'schema': 'u87-repair/1', 'date': day, 'change': change, 'failing case': failing_case,
           'files': {n: {'before': before[n], 'after': after[n]} for n in sorted(before)}}
    with open(path, 'x', encoding='ascii') as f:
        f.write(json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True) + '\n')
    return sha256_file(path)


def utc_day(now: Optional[dt.datetime] = None) -> str:
    return (now or dt.datetime.now(dt.timezone.utc)).strftime('%Y-%m-%d')


def quote(text: str) -> str:
    return urllib.parse.quote(text, safe='')
