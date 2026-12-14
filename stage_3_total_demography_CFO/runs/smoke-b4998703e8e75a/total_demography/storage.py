"""GitHub storage and SHA256-verified recovery for a Stage 3 run."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests


PREFIX = "stage_3_total_demography_CFO"
INPUT_PREFIXES = ("data/processed/", "manifests/", "research/", "handoff/")
GIT_CHUNK_BYTES = 16 * 1024**2
GIT_BUDGET_BYTES = 384 * 1024**2
RELEASE_CHUNK_BYTES = 64 * 1024**2
PUBLISH_FILE_BYTES = 16 * 1024**2
PUBLISH_TOTAL_BYTES = 64 * 1024**2
WRITE_VERIFICATION = "GIT_PUSH_FETCH_READBACK_SHA256_PASS"
RELEASE_VERIFICATION = "RELEASE_UPLOAD_READBACK_SHA256_PASS"
SNAPSHOTS = ("latest", "previous", "best", "final")
SHA1 = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
LOGGER = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """Storage operation could not be completed safely."""


class Conflict(StorageError):
    """The selected run or GitHub branch changed concurrently."""


class GitHubError(StorageError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _git_sha(data):
    digest = hashlib.sha1(f"blob {len(data)}\0".encode())
    digest.update(data)
    return digest.hexdigest()


def _file_path(value):
    if not isinstance(value, str):
        raise StorageError("Путь файла должен быть строкой")
    path = PurePosixPath(value)
    if (not path.parts or path.is_absolute() or path.as_posix() != value
            or "\\" in value or any(ord(char) < 32 for char in value)
            or any(part.lower() == ".git" or part == ".." for part in path.parts)):
        raise StorageError(f"Недопустимый путь артефакта: {value!r}")
    return value


def _run_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value):
        raise StorageError("run_id должен содержать 1–80 знаков A–Z, a–z, 0–9, '.', '_' или '-'")
    return value


def _validate_ref(ref):
    if (not isinstance(ref, str) or not ref or ref.startswith(("refs/", "-"))
            or ref == "@" or ref.endswith(".") or ".." in ref or "@{" in ref
            or any(ord(char) <= 32 or ord(char) == 127 or char in "~^:?*[\\" for char in ref)
            or any(not part or part.startswith(".") or part.endswith(".lock") for part in ref.split("/"))):
        raise StorageError("Укажите имя ветки GitHub или полный SHA для чтения")


def _digest_file(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _verified(data, entry):
    if len(data) != entry["size"] or _sha(data) != entry["sha256"]:
        raise StorageError(f"Контроль размера или SHA256 не пройден: {entry.get('path', entry.get('name'))}")
    return data


class Store:
    def __init__(self, repo, ref, token=None):
        if (not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", repo)
                or repo.split("/", 1)[1] in (".", "..")):
            raise StorageError("Репозиторий указывается в формате OWNER/REPO")
        _validate_ref(ref)
        self.repo = repo
        self.ref = ref
        self.token = token
        self.commit = None
        self.source_commit = None
        self.run_id = None
        self.pointer = {}
        self.pointer_commit = None
        self.mode = None
        self.release_issue = None
        self.release = None
        self._session = requests.Session()
        self._session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "total-demography-cfo",
        })
        if token:
            self._session.headers["Authorization"] = f"Bearer {token}"
        self._api = f"https://api.github.com/repos/{repo}"
        self._trees = {}
        self._release_assets = None

    @property
    def base(self):
        return f"{PREFIX}/runs/{self.run_id}"

    @property
    def pointer_path(self):
        return f"{self.base}/current.json"

    @property
    def index_path(self):
        return f"{PREFIX}/manifests/runs/{self.run_id}.json"

    def _context(self):
        latest = (self.pointer.get("latest") or {}).get("id", "—")
        return f"repo={self.repo}, ref={self.ref}, run_id={self.run_id or '—'}, checkpoint={latest}"

    def _request(self, method, endpoint, *, allowed=(), retry=True, **kwargs):
        url = self._api + endpoint if endpoint.startswith("/") else endpoint
        allowed_urls = (self._api + "/", "https://uploads.github.com/",
                        f"https://github.com/{self.repo}/releases/download/",
                        f"https://raw.githubusercontent.com/{self.repo}/")
        if not url.lower().startswith(tuple(value.lower() for value in allowed_urls)):
            raise StorageError("Недопустимый адрес GitHub API")
        attempts = 4 if retry else 1
        for attempt in range(attempts):
            try:
                response = self._session.request(method, url, timeout=(10, 90), **kwargs)
            except requests.RequestException:
                if attempt + 1 == attempts:
                    raise GitHubError(0, f"Сетевая ошибка GitHub {method} ({self._context()})") from None
            else:
                status = response.status_code
                if 200 <= status < 300 or status in allowed:
                    return response
                limited = status == 403 and (
                    response.headers.get("X-RateLimit-Remaining") == "0"
                    or "Retry-After" in response.headers
                )
                can_retry = status in (408, 429, 500, 502, 503, 504) or limited
                if attempt + 1 == attempts or not can_retry:
                    descriptions = {
                        401: "токен не принят", 403: "операция запрещена", 404: "ресурс недоступен",
                        409: "конфликт", 422: "изменение отклонено правилами GitHub",
                        429: "лимит запросов", 451: "ресурс заблокирован",
                    }
                    detail = "лимит API" if limited else descriptions.get(status, "запрос GitHub не выполнен")
                    raise GitHubError(status, f"GitHub HTTP {status}: {detail}, {method} ({self._context()})")
                delay = response.headers.get("Retry-After", "")
                if delay.isdigit():
                    time.sleep(min(20, int(delay)))
                    continue
            time.sleep(2**attempt)
        raise AssertionError("GitHub retry loop did not exit")

    def _head(self):
        ref = quote(self.ref, safe="/")
        return self._request("GET", f"/git/ref/heads/{ref}").json()["object"]["sha"]

    def _revision(self):
        return self.ref if SHA1.fullmatch(self.ref) else self._head()

    def _tree(self, commit):
        if commit in self._trees:
            return self._trees[commit]
        if not SHA1.fullmatch(commit):
            raise StorageError("Недопустимый SHA коммита Git")
        tree = self._request("GET", f"/git/commits/{commit}").json()["tree"]["sha"]
        payload = self._request("GET", f"/git/trees/{tree}", params={"recursive": "1"}).json()
        if payload["truncated"]:
            entries = {}
            pending = [("", tree)]
            while pending:
                prefix, current = pending.pop()
                listing = self._request("GET", f"/git/trees/{current}").json()
                if listing["truncated"]:
                    raise StorageError(f"GitHub вернул неполное дерево {current} ({self._context()})")
                for entry in listing["tree"]:
                    path = prefix + entry["path"]
                    if entry["type"] == "tree":
                        pending.append((path + "/", entry["sha"]))
                    else:
                        entries[path] = {**entry, "path": path}
        else:
            entries = {entry["path"]: entry for entry in payload["tree"] if entry["type"] != "tree"}
        if len(self._trees) >= 8:
            self._trees.pop(next(iter(self._trees)))
        self._trees[commit] = (tree, entries)
        return tree, entries

    def _blob(self, entry, commit):
        if entry["type"] != "blob" or entry["mode"] not in ("100644", "100755"):
            raise StorageError(f"Git-путь не является обычным файлом: {entry['path']}")
        sha = entry["sha"]
        if not SHA1.fullmatch(sha):
            raise StorageError(f"Некорректный Git blob SHA: {entry['path']}")
        if self.token:
            response = self._request("GET", f"/git/blobs/{sha}", headers={"Accept": "application/vnd.github.raw+json"})
        else:
            url = f"https://raw.githubusercontent.com/{self.repo}/{commit}/{quote(entry['path'])}"
            response = self._request("GET", url, headers={"Authorization": None})
        size = entry.get("size")
        if _git_sha(response.content) != sha or (size is not None and len(response.content) != size):
            raise StorageError(f"Git blob SHA или размер не совпали: {entry['path']} ({self._context()})")
        return response.content

    def _read_at(self, commit, path, *, missing=False):
        entry = self._tree(commit)[1].get(_file_path(path))
        if entry is None and missing:
            return None
        if entry is None:
            raise StorageError(f"Файл {path} отсутствует в Git {commit} ({self._context()})")
        return self._blob(entry, commit)

    def discover(self):
        self.commit = self.commit or self._revision()
        self.source_commit = self.source_commit or self.commit
        tree = self._tree(self.commit)[1]
        result = sorted(
            ({key: entry[key] for key in ("path", "sha", "size")}
             for entry in tree.values() if entry["type"] == "blob" and entry["mode"] in ("100644", "100755")
             and entry["path"].startswith(INPUT_PREFIXES)),
            key=lambda entry: entry["path"],
        )
        for prefix in INPUT_PREFIXES:
            if not any(entry["path"].startswith(prefix) for entry in result):
                raise StorageError(f"В закреплённой ревизии нет файлов {prefix} ({self._context()})")
        return result

    def read(self, path):
        """Read an ordinary provider file at the revision pinned by discovery."""
        self.commit = self.commit or self._revision()
        return self._read_at(self.commit, path)

    def read_ref(self, commit, path):
        """Read a registered historical artifact independently of the active source revision."""
        if not SHA1.fullmatch(commit):
            raise StorageError("Нужна точная историческая ревизия")
        return self._read_at(commit, path)

    def read_release(self, asset_id, expected_sha256=None, expected_size=None, *, public_url=None):
        if not isinstance(asset_id, int) or asset_id <= 0:
            raise StorageError("Некорректный GitHub Release asset ID")
        if not self.token and public_url:
            response = self._request("GET", public_url, headers={"Authorization": None})
        else:
            response = self._request(
                "GET", f"/releases/assets/{asset_id}", headers={"Accept": "application/octet-stream"}
            )
            if public_url and response.headers.get("Content-Type", "").startswith("application/json"):
                response = self._request("GET", public_url, headers={"Authorization": None})
        data = response.content
        if ((expected_size is not None and len(data) != expected_size)
                or (expected_sha256 is not None and _sha(data) != expected_sha256)):
            raise StorageError(f"Контроль GitHub Release asset {asset_id} не пройден ({self._context()})")
        return data

    def _namespace(self, path):
        _file_path(path)
        if not (path.startswith(self.base + "/") or path == self.index_path):
            raise StorageError(f"Путь принадлежит другому запуску: {path} ({self._context()})")

    def _write(self, changes, message, *, expected=None):
        for path in changes:
            self._namespace(path)
        expected = expected or {}
        uploaded = {}
        for _ in range(4):
            old = self._head()
            base_tree, entries = self._tree(old)
            for path, content in expected.items():
                sha = _git_sha(content) if content is not None else None
                if (entries.get(path) or {}).get("sha") != sha:
                    raise Conflict(f"GitHub: файл запуска {path} изменился, повторно запустите с resume ({self._context()})")
            delta = []
            for path, data in changes.items():
                current = entries.get(path)
                if data is None:
                    if current:
                        delta.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                    continue
                if current and current["type"] == "blob" and current["sha"] == _git_sha(data):
                    continue
                if path not in uploaded:
                    blob = self._request("POST", "/git/blobs", json={
                        "content": base64.b64encode(data).decode("ascii"), "encoding": "base64",
                    }).json()["sha"]
                    if blob != _git_sha(data):
                        raise StorageError(f"Сервер вернул неверный Git SHA для {path} ({self._context()})")
                    uploaded[path] = blob
                delta.append({"path": path, "mode": "100644", "type": "blob", "sha": uploaded[path]})
            if not delta:
                result = old
                break
            tree = self._request("POST", "/git/trees", json={"base_tree": base_tree, "tree": delta}).json()["sha"]
            result = self._request("POST", "/git/commits", json={
                "message": f"Stage 3 {self.run_id}: {message}", "parents": [old], "tree": tree,
            }).json()["sha"]
            ref = quote(self.ref, safe="/")
            try:
                self._request("PATCH", f"/git/refs/heads/{ref}", json={"sha": result, "force": False}, retry=False)
            except GitHubError as error:
                if error.status not in (0, 409, 422, 500, 502, 503, 504):
                    raise
                fetched = self._head()
                if fetched == result:
                    break
                if fetched == old:
                    if error.status in (409, 422):
                        raise Conflict(f"GitHub отклонил обновление ветки. Проверьте права и правила ветки ({self._context()})") from None
                    continue
            else:
                break
        else:
            raise Conflict(f"Ветка меняется одновременно с записью. Повторите запуск с resume ({self._context()})")
        observed = self._head()
        for path, data in changes.items():
            actual = self._read_at(result, path, missing=True)
            if data is None:
                match = actual is None
            else:
                match = actual is not None and _sha(actual) == _sha(data)
            observed_sha = (self._tree(observed)[1].get(path) or {}).get("sha")
            if not match or observed_sha != (_git_sha(data) if data is not None else None):
                raise Conflict(f"Git push/fetch и SHA256 не подтвердили {path} ({self._context()})")
        return result

    def _read_json(self, commit, path):
        raw = self._read_at(commit, path, missing=True)
        if raw is None:
            return None
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (UnicodeError, ValueError):
            raise StorageError(f"Некорректный манифест GitHub: {path} ({self._context()})") from None

    def _check_pointer(self, document, claim):
        if not document:
            return
        if any(document.get(key) != claim[key] for key in ("schema", "run_id", "fingerprint", "source_commit")):
            raise StorageError(f"Несовместимый манифест запуска ({self._context()})")
        if document.get("repo", "").lower() != self.repo.lower():
            raise StorageError(f"Манифест принадлежит другому репозиторию ({self._context()})")
        for label in SNAPSHOTS:
            snapshot = document.get(label)
            if snapshot is not None:
                self._validate_snapshot(snapshot)
                if snapshot["source_commit"] != claim["source_commit"]:
                    raise StorageError(f"В checkpoint изменена исходная ревизия ({self._context()})")

    def start(self, run_id, fingerprint, resume=True):
        """Claim a run namespace and prove Git and optional Release write/read/delete."""
        if not self.token or SHA1.fullmatch(self.ref):
            raise StorageError("Для записи нужны GITHUB_TOKEN и имя доступной для записи ветки")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise StorageError("Требуется fingerprint версии данных, кода, режима и модели")
        self.run_id = _run_name(run_id)
        self.mode = None
        self.release = None
        self.release_issue = None
        self._release_assets = None
        input_sha = _sha(_json(self.discover()))
        head = self._head()
        claim_path = f"{self.base}/run.json"
        claim = self._read_json(head, claim_path)
        known_paths = self._tree(head)[1]
        if claim is None and (self.index_path in known_paths or any(path.startswith(self.base + "/") for path in known_paths)):
            raise Conflict(f"Namespace уже занят ({self._context()})")
        if claim is not None and (not resume or claim.get("schema") != 1 or claim.get("run_id") != self.run_id
                                  or claim.get("fingerprint") != fingerprint or claim.get("input_tree_sha256") != input_sha
                                  or not SHA1.fullmatch(str(claim.get("source_commit")))):
            raise Conflict(f"Запуск существует. Включите resume с согласованным fingerprint или задайте новый run_id ({self._context()})")
        old_claim = claim
        if claim is None:
            claim = {"schema": 1, "run_id": self.run_id, "fingerprint": fingerprint,
                     "source_commit": self.commit, "input_tree_sha256": input_sha}
        self.source_commit = claim["source_commit"]
        self.commit = self.source_commit
        pointer = self._read_json(head, self.pointer_path)
        self._check_pointer(pointer, claim)
        self.pointer = pointer or {}
        self.pointer_commit = head if pointer else None
        self._claim = claim
        probe_path = f"{self.base}/_preflight/{uuid.uuid4().hex}.json"
        probe = _json({"run_id": self.run_id, "probe": uuid.uuid4().hex})
        changes = {probe_path: probe}
        if old_claim is None:
            changes[claim_path] = _json(claim)
        self._write(changes, "GitHub preflight", expected={claim_path: _json(old_claim) if old_claim else None})
        self._write({probe_path: None}, "remove GitHub preflight", expected={probe_path: probe})
        try:
            self._check_release()
        except Conflict:
            raise
        except StorageError as error:
            self.mode = "git_fallback"
            self.release_issue = str(error)
            LOGGER.info("GitHub Releases недоступны, включено ограниченное размещение в Git: %s", error)
        else:
            self.mode = "github_release"
            self.release_issue = None

    def _check_release(self):
        identity = _sha(_json({**self._claim, "ref": self.ref, "repo": self.repo.lower()}))
        tag = f"demography-stage3-{self.run_id}-{identity[:16]}"
        marker = f"TOTAL DEMOGRAPHY — CFO / {self.run_id}\n\nStorage identity: {identity}"
        response = self._request("GET", f"/releases/tags/{tag}", allowed=(404,))
        if response.status_code == 404:
            tag_ref = self._request("GET", f"/git/ref/tags/{tag}", allowed=(404,))
            if tag_ref.status_code != 404:
                response = self._request("GET", f"/releases/tags/{tag}", allowed=(404,))
                if response.status_code == 404:
                    raise Conflict(f"В GitHub уже существует тег {tag} без релиза запуска ({self._context()})")
            else:
                try:
                    response = self._request("POST", "/releases", retry=False, json={
                        "tag_name": tag, "target_commitish": self.source_commit, "name": f"Stage 3 {self.run_id}",
                        "body": marker, "draft": False, "prerelease": True, "make_latest": "false",
                    })
                except GitHubError as error:
                    if error.status not in (0, 409, 422, 500, 502, 503, 504):
                        raise
                    response = self._request("GET", f"/releases/tags/{tag}", allowed=(404,))
                    if response.status_code == 404:
                        raise error
        release = response.json()
        if release.get("tag_name") != tag or release.get("body") != marker or release.get("draft"):
            raise Conflict(f"GitHub Release {tag} принадлежит другому издателю ({self._context()})")
        self.release = release
        self._release_assets = None
        name = f"probe-{uuid.uuid4().hex}.bin"
        data = uuid.uuid4().bytes
        probe = self._upload_asset(name, data)
        try:
            self.read_release(probe["id"], _sha(data), len(data))
        finally:
            self._request("DELETE", f"/releases/assets/{probe['id']}")
            self._release_assets.pop(name, None)
        response = self._request("GET", f"/releases/assets/{probe['id']}", allowed=(404,))
        if response.status_code != 404 or name in self._list_assets(refresh=True):
            raise StorageError(f"GitHub не подтвердил удаление служебного файла релиза ({self._context()})")

    def _list_assets(self, refresh=False):
        if refresh or self._release_assets is None:
            assets = {}
            for page in range(1, 12):
                listing = self._request("GET", f"/releases/{self.release['id']}/assets", params={
                    "per_page": 100, "page": page,
                }).json()
                for asset in listing:
                    assets[asset["name"]] = asset
                if len(listing) < 100:
                    break
            self._release_assets = assets
        return self._release_assets

    def _upload_asset(self, name, data):
        url = self.release["upload_url"].split("{", 1)[0]
        if not re.fullmatch(r"https://uploads\.github\.com/repos/[^/]+/[^/]+/releases/[0-9]+/assets", url):
            raise StorageError(f"Некорректный URL загрузки GitHub Releases ({self._context()})")
        for attempt in range(4):
            assets = self._list_assets(refresh=attempt > 0)
            existing = assets.get(name)
            if existing and existing["state"] == "uploaded":
                return existing
            if existing and existing["state"] == "starter":
                self._request("DELETE", f"/releases/assets/{existing['id']}", allowed=(404,))
                assets.pop(name, None)
            if len(assets) >= 1000:
                raise GitHubError(422, f"Достигнут предел 1000 файлов в GitHub Release ({self._context()})")
            try:
                response = self._request("POST", url, params={"name": name}, data=data, retry=False,
                                         headers={"Content-Type": "application/octet-stream"})
            except GitHubError as error:
                if error.status not in (0, 409, 422, 500, 502, 503, 504) or attempt == 3:
                    raise
                time.sleep(2**attempt)
            else:
                asset = response.json()
                assets[name] = asset
                return asset
        raise AssertionError("Release retry loop did not exit")

    def _release_part(self, generation, data):
        checksum = _sha(data)
        name = f"p-{generation}-{checksum}.bin"
        asset = self._upload_asset(name, data)
        self.read_release(asset["id"], checksum, len(data))
        return {"kind": "release", "name": name, "asset_id": asset["id"], "size": len(data),
                "sha256": checksum, "url": asset["browser_download_url"], "verification": RELEASE_VERIFICATION}

    def _git_part(self, data):
        checksum = _sha(data)
        path = f"{self.base}/_objects/{checksum}.bin"
        budget_path = f"{self.base}/git_budget.json"
        for _ in range(4):
            head = self._head()
            prior = self._read_at(head, path, missing=True)
            if prior is not None:
                _verified(prior, {"sha256": checksum, "size": len(data), "path": path})
                commit = head
                break
            budget = self._read_json(head, budget_path)
            spent = (budget or {}).get("bytes", 0)
            if not isinstance(spent, int) or spent < 0 or spent + len(data) > GIT_BUDGET_BYTES:
                raise StorageError(
                    f"Git fallback превысит лимит {GIT_BUDGET_BYTES} новых байт в истории запуска. "
                    f"Разрешите GitHub Releases и повторите с resume ({self._context()})"
                )
            try:
                commit = self._write({path: data, budget_path: _json({"bytes": spent + len(data)})},
                                     "store SHA256-addressed Git part",
                                     expected={path: None, budget_path: _json(budget) if budget is not None else None})
            except Conflict:
                continue
            break
        else:
            raise Conflict(f"Конфликт Git fallback ({self._context()})")
        return {"kind": "git", "path": path, "commit": commit, "size": len(data), "sha256": checksum,
                "url": f"https://raw.githubusercontent.com/{self.repo}/{commit}/{quote(path)}",
                "verification": WRITE_VERIFICATION}

    def _new_pointer(self):
        return {**self._claim, "repo": self.repo, "ref": self.ref}

    def _save_pointer(self, pointer, message, *, before=None):
        data = _json(pointer)
        expected = _json(self.pointer) if self.pointer else None
        guards = {self.pointer_path: expected, self.index_path: expected}
        guards.update(before or {})
        commit = self._write({self.pointer_path: data, self.index_path: data}, message, expected=guards)
        self.pointer = pointer
        self.pointer_commit = commit
        return commit

    def _ensure_started(self):
        if self.mode is None:
            raise StorageError("Перед записью вызовите Store.start(run_id, fingerprint)")

    def _snapshots(self, pointer):
        return [pointer[label] for label in SNAPSHOTS if pointer.get(label)]

    def _release_ids(self, snapshots):
        return {part["asset_id"] for snapshot in snapshots for entry in snapshot["files"].values()
                for part in entry["parts"] if part["kind"] == "release"}

    def checkpoint(self, root, meta):
        """Publish a full verified snapshot and retain latest, previous, best and final."""
        self._ensure_started()
        if not isinstance(meta, dict):
            raise StorageError("Метаданные checkpoint должны быть словарём JSON")
        meta = json.loads(_json(meta))
        root = Path(root)
        if not root.is_dir() or root.is_symlink():
            raise StorageError(f"Каталог checkpoint недоступен: {root}")
        head = self._head()
        current = self._read_json(head, self.pointer_path) or {}
        if current != self.pointer:
            raise Conflict(f"Указатель запуска изменился. Повторите с resume ({self._context()})")
        generation = (current.get("latest") or {}).get("id", "start")
        known = {(entry["sha256"], entry["size"]): entry["parts"]
                 for snapshot in self._snapshots(current) for entry in snapshot["files"].values()}
        files = {}
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or (not path.is_dir() and not path.is_file()):
                raise StorageError(f"Checkpoint содержит нестандартный файл: {path}")
            if not path.is_file():
                continue
            relative = _file_path(path.relative_to(root).as_posix())
            checksum, size = _digest_file(path)
            key = checksum, size
            parts = known.get(key)
            if parts is None:
                parts = self._upload_file(path, checksum, size, generation)
                known[key] = parts
            files[relative] = {"path": relative, "size": size, "sha256": checksum, "parts": parts}
        latest = current.get("latest")
        if latest and latest["files"] == files and latest["meta"] == meta:
            self._rotate_release()
            return latest
        snapshot = {"id": uuid.uuid4().hex, "complete": True, "source_commit": self.source_commit,
                    "meta": meta, "files": files}
        next_pointer = {**(current or self._new_pointer()), "latest": snapshot, "previous": latest}
        for label in ("best", "final"):
            if meta.get(label) is True:
                next_pointer[label] = snapshot
        if meta.get("final") is True and current.get("final"):
            # A game release pinned to an earlier final pointer remains recoverable.
            permanent = set(current.get("published_final_assets", []))
            permanent.update(self._release_ids([current["final"]]))
            next_pointer["published_final_assets"] = sorted(permanent)
        self._validate_snapshot(snapshot)
        self._save_pointer(next_pointer, f"verify checkpoint {snapshot['id']}")
        self._rotate_release()
        return snapshot

    def _upload_file(self, path, checksum, size, generation):
        digest = hashlib.sha256()
        length = 0
        parts = []
        with path.open("rb") as handle:
            while True:
                chunk_size = RELEASE_CHUNK_BYTES if self.mode == "github_release" else GIT_CHUNK_BYTES
                data = handle.read(chunk_size)
                if not data:
                    break
                digest.update(data)
                length += len(data)
                if self.mode == "github_release":
                    try:
                        parts.append(self._release_part(generation, data))
                        continue
                    except GitHubError as error:
                        if error.status not in (401, 403, 404, 405, 422, 423, 451):
                            raise
                        self.mode = "git_fallback"
                        self.release_issue = str(error)
                parts.extend(self._git_part(data[offset:offset + GIT_CHUNK_BYTES])
                             for offset in range(0, len(data), GIT_CHUNK_BYTES))
        if length != size or digest.hexdigest() != checksum:
            raise StorageError(f"Файл изменился во время публикации checkpoint: {path} ({self._context()})")
        return parts

    def _rotate_release(self):
        if self.release is None:
            return
        try:
            assets = self._list_assets(refresh=True)
            current = self._read_json(self._head(), self.pointer_path)
            live = self._release_ids(self._snapshots(current))
            live.update(current.get("published_final_assets", []))
            active = current["latest"]["id"]
            for name, asset in assets.copy().items():
                match = re.fullmatch(r"p-(start|[0-9a-f]{32})-[0-9a-f]{64}\.bin", name)
                if match and match[1] != active and asset["id"] not in live:
                    self._request("DELETE", f"/releases/assets/{asset['id']}", allowed=(404,))
                    assets.pop(name, None)
        except GitHubError as error:
            LOGGER.warning("Проверенная точка сохранена, временные файлы будут очищены после следующей точки: %s", error)

    def publish(self, files):
        """Version small deliverables inside the run and record commit/SHA256 addresses."""
        self._ensure_started()
        if not isinstance(files, dict) or not files:
            raise StorageError("Публикуемые файлы должны быть непустым словарём path → bytes")
        merged = {}
        expected = {}
        head = self._head()
        for path, data in files.items():
            _file_path(path)
            first = path.split("/", 1)[0]
            if first.startswith("_") or first in {"run.json", "current.json", "git_budget.json"}:
                raise StorageError(f"Путь зарезервирован для хранилища: {path}")
            if not isinstance(data, bytes) or len(data) > PUBLISH_FILE_BYTES:
                raise StorageError(f"Файл публикации должен быть bytes размером до {PUBLISH_FILE_BYTES}: {path}")
            merged[f"{self.base}/{path}"] = data
            expected[f"{self.base}/{path}"] = self._read_at(head, f"{self.base}/{path}", missing=True)
        if sum(map(len, merged.values())) > PUBLISH_TOTAL_BYTES:
            raise StorageError(f"Пакет публикации превышает {PUBLISH_TOTAL_BYTES} байт")
        expected[self.pointer_path] = _json(self.pointer) if self.pointer else None
        commit = self._write(merged, "publish versioned run files", expected=expected)
        published = dict((self.pointer.get("published") or {}).get("files", {}))
        for path, data in files.items():
            full_path = f"{self.base}/{path}"
            published[path] = {"commit": commit, "path": full_path, "sha256": _sha(data), "size": len(data),
                               "url": f"https://raw.githubusercontent.com/{self.repo}/{commit}/{quote(full_path)}"}
        pointer = dict(self.pointer or self._new_pointer())
        pointer["published"] = {"commit": commit, "files": published, "verification": WRITE_VERIFICATION}
        self._save_pointer(pointer, "verify published file index", before=merged)
        return commit

    def _validate_snapshot(self, snapshot):
        try:
            if (not isinstance(snapshot, dict) or snapshot["complete"] is not True
                    or not re.fullmatch(r"[0-9a-f]{32}", snapshot["id"])
                    or not SHA1.fullmatch(snapshot["source_commit"])
                    or not isinstance(snapshot["meta"], dict)):
                raise ValueError
            for path, entry in snapshot["files"].items():
                _file_path(path)
                if (entry["path"] != path or not SHA256.fullmatch(entry["sha256"])
                        or type(entry["size"]) is not int or entry["size"] < 0):
                    raise ValueError
                size = 0
                for part in entry["parts"]:
                    amount = part["size"]
                    if not SHA256.fullmatch(part["sha256"]) or type(amount) is not int or amount <= 0:
                        raise ValueError
                    if part["kind"] == "git":
                        if not SHA1.fullmatch(part["commit"]) or part["path"] != f"{self.base}/_objects/{part['sha256']}.bin":
                            raise ValueError
                    elif part["kind"] == "release":
                        if type(part["asset_id"]) is not int or part["asset_id"] <= 0:
                            raise ValueError
                    else:
                        raise ValueError
                    size += amount
                if size != entry["size"]:
                    raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError):
            raise StorageError(f"Некорректный манифест checkpoint ({self._context()})") from None

    def _restore_snapshot(self, snapshot, root):
        self._validate_snapshot(snapshot)
        root = Path(root)
        if root.is_symlink():
            raise StorageError(f"Восстановление требует обычный локальный каталог: {root}")
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="demography-restore-", dir=root.parent) as temp:
            stage = Path(temp)
            for relative, entry in snapshot["files"].items():
                path = stage / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with path.open("xb") as output:
                    for part in entry["parts"]:
                        if part["kind"] == "release":
                            data = self.read_release(part["asset_id"], part["sha256"], part["size"], public_url=part.get("url"))
                        else:
                            data = _verified(self._read_at(part["commit"], part["path"]), part)
                        digest.update(data)
                        output.write(data)
                if digest.hexdigest() != entry["sha256"] or path.stat().st_size != entry["size"]:
                    raise StorageError(f"Локальный SHA256 не совпал после скачивания {relative} ({self._context()})")
            if not root.exists() or (root.is_dir() and not any(root.iterdir())):
                os.replace(stage, root)
                return
            if not root.is_dir():
                raise StorageError(f"Восстановление требует обычный локальный каталог: {root}")
            for relative in snapshot["files"]:
                parent = root
                for component in PurePosixPath(relative).parts[:-1]:
                    parent /= component
                    if parent.is_symlink():
                        raise StorageError(f"Локальная ссылка в пути восстановления: {parent}")
                    parent.mkdir(exist_ok=True)
                if (root / relative).is_dir():
                    raise StorageError(f"Каталог занимает путь файла восстановления: {root / relative}")
            for relative in snapshot["files"]:
                os.replace(stage / relative, root / relative)

    def restore(self, root):
        """Restore the latest completed checkpoint. Return its stage metadata."""
        self._ensure_started()
        snapshot = self.pointer.get("latest")
        if snapshot is None:
            return {}
        self._restore_snapshot(snapshot, root)
        # The caller can update local progress without mutating the verified Git pointer.
        return json.loads(_json(snapshot["meta"]))


def recover(repo, ref, run_id, destination, selection="final"):
    """Restore a public run's selected snapshot without a GitHub PAT or write calls."""
    if selection not in SNAPSHOTS:
        raise StorageError(f"Неизвестный вид checkpoint: {selection!r}")
    store = Store(repo, ref)
    store.run_id = _run_name(run_id)
    revision = store._revision()
    claim = store._read_json(revision, f"{store.base}/run.json")
    pointer = store._read_json(revision, store.pointer_path)
    if claim is None or pointer is None:
        raise StorageError(f"Запуск не опубликован ({store._context()})")
    store._check_pointer(pointer, claim)
    snapshot = pointer.get(selection)
    if snapshot is None:
        raise StorageError(f"Запуск не содержит завершённый checkpoint {selection} ({store._context()})")
    store._restore_snapshot(snapshot, destination)
    return snapshot
