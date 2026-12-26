"""What the run reads from the registry and the component, and what it deposits on the component (fields 344-44 and
344-55; 344-86, the author's acts).

Reads are made without a key, through OSF's public interface, with a neutral client name: this registration's record
(Unit 83's registration_gate.registration_record and registration_problems, reused unchanged), whether the component
is public, the addendum's time (344-55, step 3: the creation time of the first version of its manifest file, as OSF's
public interface serves it, date_created) and the component's public log of changes of privacy. The manifest is found
in the component's storage by its name and by the SHA-256 of this stage's manifest; it must be the only file of that
name and hold one version only, since any removal or replacement of the addendum's manifest voids the bank rule
(344-55). Any return of the component to private before the bank commitment is deposited voids it too, so the log is
read for a change to private at or after the addendum's time.

Deposits (the bank commitment, any repair file and the runtime freeze record) are made with the component's token,
read from the environment only here and never printed or stored, each uploaded under a name that carries the first
twelve characters of its SHA-256 so that no deposit can become a new version of another file, and each read back by
hash; a file already deposited is found by its hash and not uploaded again (Unit 83's freeze.deposit, generalised).
The token goes only to the registry's own hosts over https (Unit 83's redirect rule).
"""
import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

from p21base import registration_gate as unit83_gate
from p21base.common import GateError

from . import cfg

OSF_API = 'https://api.osf.io/v2/'
FILES_API = 'https://files.osf.io/v1/resources/'
TOKEN_ENV = 'OSF_COMPONENT_TOKEN'
USER_AGENT = 'p21-lane-deposit'
MAX_PAGES = 200


def public_get(url):
    """One public record of OSF's interface, read without a key: (body, SHA-256 of the response bytes)."""
    return unit83_gate.registry_get(url)


def registration(identifier, *, record_of=None):
    """This registration's record as the registry serves it, with Unit 83's list of why it does not read registered."""
    record = (record_of or unit83_gate.registration_record)(identifier)
    return record, unit83_gate.registration_problems(record)


def component_public(node, *, get=None):
    """Whether the component reads public, without a key (344-55, step 2). A refusal to read without a key means it is
    not public."""
    get = get or public_get
    try:
        body, sha = get(OSF_API + 'nodes/' + node + '/')
    except Exception as exc:
        return {'public': False, 'why': 'not readable without a key: ' + type(exc).__name__}
    data = (body or {}).get('data') or {}
    attributes = data.get('attributes') or {}
    return {'public': attributes.get('public') is True and data.get('id') == node, 'response_sha256': sha,
            'date_modified': attributes.get('date_modified')}


def addendum_time(manifest_name, manifest_sha256, node, *, get=None):
    """The addendum's time (344-55, step 3): the date_created of the first version of the one file of the component's
    storage named `manifest_name`, which must hold this stage's manifest bytes and have one version only. Returns with
    it every file the component's storage holds, by its path, SHA-256, date_modified and current version ('held'), so
    that the files the manifest lists can be checked against what the component holds (`missing_files`) and when each
    was uploaded (`files_held_after`)."""
    get = get or public_get
    reads, named, held, queue = [], [], [], [OSF_API + 'nodes/' + node + '/files/osfstorage/']
    while queue and len(reads) < MAX_PAGES:
        url = queue.pop(0)
        body, sha = get(url)
        reads.append({'url': url, 'sha256': sha})
        for item in body.get('data') or []:
            a = item.get('attributes') or {}
            if a.get('kind') == 'folder':
                related = (((item.get('relationships') or {}).get('files') or {}).get('links') or {}).get('related') or {}
                href = related.get('href') if isinstance(related, dict) else related
                if isinstance(href, str):
                    queue.append(href)
                continue
            file_sha = ((a.get('extra') or {}).get('hashes') or {}).get('sha256')
            held.append({'path': a.get('materialized_path'), 'sha256': file_sha,
                         'date_modified': a.get('date_modified'), 'current_version': a.get('current_version')})
            if a.get('name') == manifest_name:
                named.append({'file_id': item.get('id'), 'path': a.get('materialized_path'), 'sha256': file_sha,
                              'current_version': a.get('current_version')})
        following = (body.get('links') or {}).get('next')
        if isinstance(following, str) and following:
            queue.append(following)
    if not named:
        raise GateError('the public component %s holds no file named %s: the addendum is not deposited, or the component '
                        'is not public' % (node, manifest_name))
    if len(named) > 1:
        raise GateError('the component holds %d files named %s; the addendum\'s manifest is one file' % (len(named), manifest_name))
    entry = named[0]
    if entry['sha256'] != manifest_sha256:
        raise GateError('the deposited manifest (sha256 %s) is not this stage\'s (sha256 %s)' % (entry['sha256'], manifest_sha256))
    if str(entry['current_version']) != '1':
        raise GateError('the addendum\'s manifest is at version %s: a replacement of the manifest voids the bank rule (344-55)'
                        % entry['current_version'])
    url = OSF_API + 'files/' + str(entry['file_id']) + '/versions/'
    body, sha = get(url)
    reads.append({'url': url, 'sha256': sha})
    versions = body.get('data') or []
    total = ((body.get('links') or {}).get('meta') or {}).get('total')
    firsts = [v for v in versions if str(v.get('id')) == '1']
    if len(versions) != 1 or not firsts or total not in (None, 1):
        raise GateError('the addendum\'s manifest lists more than its first version: a replacement voids the bank rule')
    created = (firsts[0].get('attributes') or {}).get('date_created')
    if not isinstance(created, str) or not created.strip():
        raise GateError('the first version of the addendum\'s manifest carries no date_created')
    return {'component': node, 'file_id': entry['file_id'], 'path': entry['path'], 'manifest_name': manifest_name,
            'manifest_sha256': manifest_sha256, 'versions': 1, 'date_created': created,
            'read_utc': cfg.iso(cfg.utc_now()), 'reads': reads, 'held': held}


def files_held_after(listed, held, addendum_utc):
    """The files the addendum's manifest lists whose copy on the component (the one with the listed SHA-256 at a path
    ending in the listed path) was uploaded after the addendum's time, or carries no time that can be read. OSF gives a
    file of its storage the date_modified of its latest version, so a copy with the listed bytes whose latest version is
    not later than the manifest's first version held those bytes at the addendum's time (344-55, step 3: "every file of
    the code with its SHA-256, its difference from Unit 83's registered code, and a manifest. Its time is the creation
    time of the first version of its manifest file"; 344-14). A listed file the component does not hold is named by
    `missing_files`, not here."""
    limit = cfg.parse_time(addendum_utc)
    late = []
    for rel, sha in sorted(listed.items()):
        copies = [entry for entry in held if isinstance(entry.get('sha256'), str)
                  and entry['sha256'].lower() == str(sha).lower()
                  and ('/' + str(entry.get('path') or '').lstrip('/')).endswith('/' + rel)]
        if not copies:
            continue
        times = []
        for entry in copies:
            try:
                times.append(cfg.parse_time(entry.get('date_modified')))
            except (TypeError, ValueError):
                continue
        if not any(when <= limit for when in times):
            late.append(rel)
    return late


def missing_files(listed, held):
    """The files the addendum's manifest lists ({relative path: SHA-256}) that the component does not hold: a listed
    file is held where a file of the component's storage has its SHA-256 and a path ending in its relative path."""
    by_sha = {}
    for entry in held:
        sha = entry.get('sha256')
        if isinstance(sha, str):
            by_sha.setdefault(sha.lower(), []).append(str(entry.get('path') or ''))
    return sorted(rel for rel, sha in listed.items()
                  if not any(('/' + path.lstrip('/')).endswith('/' + rel) for path in by_sha.get(str(sha).lower(), [])))


def privacy_changes(node, since, *, get=None):
    """The component's public log of changes of privacy, read against `since` (an ISO time, the addendum's): every
    change to private at or after it, any of which before the bank commitment is deposited voids the bank rule
    (344-55); and the last change of privacy at or before it ('last_before'), which must be a change to public, since
    the component is made public before the code addendum is deposited (344-55, step 2) and the bank rule rests on a
    block mined at least a day after the code addendum is public (344-14)."""
    get = get or public_get
    when = cfg.parse_time(since)
    found, last, reads, url = [], None, [], OSF_API + 'nodes/' + node + '/logs/?page[size]=100'
    while url and len(reads) < MAX_PAGES:
        body, sha = get(url)
        reads.append({'url': url, 'sha256': sha})
        for item in body.get('data') or []:
            a = item.get('attributes') or {}
            action = a.get('action')
            logged = a.get('date')
            if action not in ('made_public', 'made_private') or not isinstance(logged, str):
                continue
            moment = cfg.parse_time(logged)
            if action == 'made_private' and moment >= when:
                found.append({'action': action, 'date': logged})
            if moment <= when and (last is None or moment > cfg.parse_time(last['date'])):
                last = {'action': action, 'date': logged}
        following = (body.get('links') or {}).get('next')
        url = following if isinstance(following, str) and following else None
    return {'made_private': found, 'last_before': last, 'reads': reads}


# ---- Deposits with the component token.

class _TokenStaysWithOSF(urllib.request.HTTPRedirectHandler):
    """A redirect is followed, but the token goes only to the registry's own hosts over https (Unit 83's rule)."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        parts = urllib.parse.urlsplit(newurl)
        host = (parts.hostname or '').lower()
        if new is not None and not (parts.scheme == 'https' and (host == 'osf.io' or host.endswith('.osf.io'))):
            for store in (new.headers, new.unredirected_hdrs):
                for name in [n for n in store if n.lower() == 'authorization']:
                    del store[name]
        return new


def _token_request(url, token, data=None, method='GET', opener=None):
    headers = {'Authorization': 'Bearer ' + token, 'User-Agent': USER_AGENT}
    if data is not None:
        headers['Content-Type'] = 'application/octet-stream'
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = opener or urllib.request.build_opener(_TokenStaysWithOSF())
    with opener.open(request, timeout=120) as response:
        return response.read(50_000_001)


def held_hashes(node, token, *, request=None):
    """The SHA-256 of each file in the component's storage, with its download address, read with the token."""
    request = request or _token_request
    found, queue = {}, [OSF_API + 'nodes/%s/files/osfstorage/' % node]
    while queue and len(found) < 5000:
        body = json.loads(request(queue.pop(0), token))
        for item in body.get('data') or []:
            attributes = item.get('attributes') or {}
            if attributes.get('kind') == 'folder':
                related = (((item.get('relationships') or {}).get('files') or {}).get('links') or {}).get('related') or {}
                href = related.get('href') if isinstance(related, dict) else related
                if isinstance(href, str):
                    queue.append(href)
                continue
            sha = ((attributes.get('extra') or {}).get('hashes') or {}).get('sha256')
            link = (item.get('links') or {}).get('download')
            if isinstance(sha, str):
                found[sha.lower()] = link
        following = (body.get('links') or {}).get('next')
        if isinstance(following, str):
            queue.append(following)
    return found


def deposit(node, paths, *, request=None, token=None):
    """Upload each file to the component and read it back by hash; a file the component already holds is found by its
    hash. Returns {path name: {'sha256', 'name', 'url'}}. Raises when the token is absent or a read-back differs."""
    token = token if token is not None else os.environ.get(TOKEN_ENV)
    if not token:
        raise GateError(TOKEN_ENV + ' is absent: the component token is needed to deposit on the component')
    request = request or _token_request
    held = held_hashes(node, token, request=request)
    out = {}
    for path in paths:
        path = Path(path)
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in held:
            out[path.name] = {'sha256': sha, 'name': None, 'url': held[sha], 'already_held': True}
            continue
        name = '%s-%s%s' % (path.stem, sha[:12], path.suffix)
        url = FILES_API + '%s/providers/osfstorage/?kind=file&name=%s' % (node, urllib.parse.quote(name))
        body = json.loads(request(url, token, data=data, method='PUT'))
        link = ((body.get('data') or {}).get('links') or {}).get('download')
        back = request(link, token) if isinstance(link, str) else b''
        if hashlib.sha256(back).hexdigest() != sha:
            raise GateError('the deposited copy of %s does not read back with its hash; upload it by hand and run the same '
                            'command' % path.name)
        out[path.name] = {'sha256': sha, 'name': name, 'url': link, 'already_held': False}
    return out
