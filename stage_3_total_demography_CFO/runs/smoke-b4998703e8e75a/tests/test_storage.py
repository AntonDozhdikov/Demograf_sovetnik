import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlparse

from total_demography import storage


REPO = "owner/demo"


def digest(value):
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Response:
    def __init__(self, value=None, status=200, data=None):
        self.status_code = status
        self.content = data if data is not None else json.dumps(value).encode()
        self.headers = {}

    def json(self):
        return json.loads(self.content)


class GitHub:
    def __init__(self, releases=True):
        self.gh_release = releases
        self.blobs = {}
        self.trees = {}
        self.commits = {}
        self.assets = {}
        self.release = None
        self.serial = 0
        self.reject_patch = False
        self.rotate_head = False
        self.bad_release_readback = False
        self.requests = []
        self.headers = {}
        self.head = self._external_commit({f"{prefix}real.csv": b"source" for prefix in storage.INPUT_PREFIXES})

    def _blob(self, data):
        sha = storage._git_sha(data)
        self.blobs[sha] = data
        return sha

    def _tree(self, paths):
        sha = digest(paths)
        self.trees[sha] = paths
        return sha

    def _external_commit(self, changes):
        previous = getattr(self, "head", None)
        paths = self.trees[self.commits[previous]["tree"]].copy() if previous else {}
        paths.update({path: self._blob(data) for path, data in changes.items()})
        tree = self._tree(paths)
        content = {"tree": tree, "parents": [previous], "message": "outside Stage 3"}
        sha = digest(content)
        self.commits[sha] = content
        return sha

    def request(self, method, url, *, json=None, params=None, data=None, **options):
        self.requests.append((method, url, json))
        parsed = urlparse(url)
        if parsed.netloc == "raw.githubusercontent.com":
            revision, path = unquote(parsed.path).split("/", 4)[3:]
            current = self.trees[self.commits[revision]["tree"]]
            sha = current.get(path)
            return Response(data=self.blobs[sha]) if sha else Response(status=404)
        if parsed.netloc == "github.com":
            name = unquote(parsed.path.rsplit("/", 1)[1])
            for asset, payload in self.assets.values():
                if asset["name"] == name:
                    return Response(data=payload)
            return Response(status=404)
        path = unquote(parsed.path).removeprefix("/repos/" + REPO)
        if path == "/git/ref/heads/main":
            return Response({"object": {"sha": self.head}})
        if path == "/git/refs/heads/main" and method == "PATCH":
            assert not json["force"]
            if self.reject_patch:
                return Response(status=422)
            if self.rotate_head:
                self.head = self._external_commit({"outside.md": b"a concurrent commit"})
                self.rotate_head = False
            if self.commits[json["sha"]]["parents"] != [self.head]:
                return Response(status=422)
            self.head = json["sha"]
            return Response({"object": {"sha": self.head}})
        if path.startswith("/git/commits/"):
            sha = path.rsplit("/", 1)[1]
            return Response({"tree": {"sha": self.commits[sha]["tree"]}})
        if path == "/git/commits":
            sha = digest(json)
            self.commits[sha] = json
            return Response({"sha": sha}, status=201)
        if path.startswith("/git/trees/"):
            paths = self.trees[path.rsplit("/", 1)[1]]
            return Response({"truncated": False, "tree": [
                {"path": file, "sha": sha, "size": len(self.blobs[sha]), "mode": "100644", "type": "blob"}
                for file, sha in paths.items()
            ]})
        if path == "/git/trees":
            paths = self.trees[json["base_tree"]].copy()
            for entry in json["tree"]:
                if entry["sha"] is None:
                    paths.pop(entry["path"], None)
                else:
                    paths[entry["path"]] = entry["sha"]
            return Response({"sha": self._tree(paths)}, status=201)
        if path.startswith("/git/blobs/"):
            return Response(data=self.blobs[path.rsplit("/", 1)[1]])
        if path == "/git/blobs":
            return Response({"sha": self._blob(base64.b64decode(json["content"]))}, status=201)
        if path.startswith("/releases/tags/"):
            tag = path.rsplit("/", 1)[1]
            return Response(self.release) if self.release and self.release["tag_name"] == tag else Response(status=404)
        if path.startswith("/git/ref/tags/"):
            return Response(status=404)
        if path == "/releases":
            if not self.gh_release:
                return Response(status=403)
            self.release = {**json, "id": 1, "upload_url": f"https://uploads.github.com/repos/{REPO}/releases/1/assets{{?name,label}}"}
            return Response(self.release, status=201)
        if path == "/releases/1/assets" and method == "GET":
            return Response([asset for asset, _ in self.assets.values()])
        if path == "/releases/1/assets" and method == "POST":
            self.serial += 1
            name = params["name"]
            asset = {"id": self.serial, "name": name, "state": "uploaded", "size": len(data),
                     "browser_download_url": f"https://github.com/{REPO}/releases/download/mock/{name}"}
            self.assets[self.serial] = (asset, data)
            return Response(asset, status=201)
        if path.startswith("/releases/assets/"):
            asset_id = int(path.rsplit("/", 1)[1])
            if asset_id not in self.assets:
                return Response(status=404)
            if method == "DELETE":
                self.assets.pop(asset_id)
                return Response(status=204)
            asset, payload = self.assets[asset_id]
            if self.bad_release_readback and not asset["name"].startswith("probe-"):
                payload = b"mismatch"
            return Response(data=payload)
        raise AssertionError((method, path))


class StorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name)
        self.addCleanup(patch.stopall)

    def mock_store(self, *, releases=True):
        gh = GitHub(releases=releases)
        patch.object(storage.requests, "Session", lambda: gh).start()
        patch.object(storage.time, "sleep", lambda seconds: None).start()
        return gh, storage.Store(REPO, "main", "test-token")

    def test_discover_is_pinned_and_main_writes_reconcile(self):
        gh, store = self.mock_store()
        original_commit = gh.head
        catalog = store.discover()
        assert len(catalog) == len(storage.INPUT_PREFIXES)
        assert set(catalog[0]) == {"path", "sha", "size"}
        gh.rotate_head = True
        store.start("test-run", "versions")
        assert store.mode == "github_release"
        assert store.commit == original_commit
        assert gh.assets == {}
        outside = gh.trees[gh.commits[gh.head]["tree"]]["outside.md"]
        assert gh.blobs[outside] == b"a concurrent commit"
        assert all("/_preflight/" not in path for path in gh.trees[gh.commits[gh.head]["tree"]])
        gh.head = gh._external_commit({catalog[0]["path"]: b"modified source"})
        assert store.read(catalog[0]["path"]) == b"source"
        competitor = storage.Store(REPO, "main", "another-token")
        with self.assertRaisesRegex(storage.Conflict, "fingerprint"):
            competitor.start("test-run", "versions")


    def test_release_dedup_rotation_public_recovery_and_versioned_files(self):
        gh, store = self.mock_store()
        store.start("demo", "versions")
        root = self.temp / "out"
        root.mkdir()
        (root / "constant.txt").write_bytes(b"constant")
        (root / "mutable.txt").write_bytes(b"one")
        (root / "empty.txt").touch()
        one = store.checkpoint(root, {"stage": 1, "best": True})
        (root / "mutable.txt").write_bytes(b"two")
        two = store.checkpoint(root, {"stage": 2})
        (root / "mutable.txt").write_bytes(b"three")
        three = store.checkpoint(root, {"stage": 3})
        (root / "mutable.txt").write_bytes(b"four")
        four = store.checkpoint(root, {"stage": 4, "final": True})
        assert store.pointer["latest"] == store.pointer["final"] == four
        assert store.pointer["best"] == one
        assert store.pointer["previous"] == three
        assert one["files"]["constant.txt"] == four["files"]["constant.txt"]
        assert two["files"]["mutable.txt"]["parts"][0]["asset_id"] not in gh.assets
        assert len(gh.assets) == 4
        commit = store.publish({"src/engine.py": b"def engine():\n    return 17\n"})
        published = store.pointer["published"]["files"]["src/engine.py"]
        assert published["commit"] == commit
        assert store.pointer_commit == gh.head
        assert store._read_at(commit, published["path"]).startswith(b"def engine")
        first_final_commit = store.pointer_commit
        recovered = storage.recover(REPO, first_final_commit, "demo", self.temp / "recovered")
        assert recovered == four
        assert (self.temp / "recovered" / "mutable.txt").read_bytes() == b"four"
        assert (self.temp / "recovered" / "empty.txt").stat().st_size == 0
        restarted = storage.Store(REPO, "main", "test-token")
        restarted.start("demo", "versions")
        local_meta = restarted.restore(self.temp / "resumed")
        assert local_meta == {"stage": 4, "final": True}
        local_meta["timings"] = {"5": 0.1}
        assert "timings" not in restarted.pointer["latest"]["meta"]
        assert restarted.source_commit == one["source_commit"] == restarted.commit
        (root / "mutable.txt").write_bytes(b"five")
        restarted.checkpoint(root, {"stage": 5, "final": True})
        (root / "mutable.txt").write_bytes(b"six")
        restarted.checkpoint(root, {"stage": 6})
        recovered = storage.recover(REPO, first_final_commit, "demo", self.temp / "earlier-final")
        assert recovered == four
        assert (self.temp / "earlier-final" / "mutable.txt").read_bytes() == b"four"


    def test_bounded_git_fallback_and_readback(self):
        gh, store = self.mock_store(releases=False)
        patch.object(storage, "GIT_CHUNK_BYTES", 4).start()
        patch.object(storage, "GIT_BUDGET_BYTES", 16).start()
        store.start("fallback", "versions")
        assert store.mode == "git_fallback"
        assert "HTTP 403" in store.release_issue
        root = self.temp / "out"
        root.mkdir()
        model = root / "model.safetensors"
        model.write_bytes(b"abcdefghijkl")
        one = store.checkpoint(root, {"stage": 1})
        assert [part["size"] for part in one["files"][model.name]["parts"]] == [4, 4, 4]
        assert all(part["verification"] == storage.WRITE_VERIFICATION for part in one["files"][model.name]["parts"])
        model.write_bytes(b"ABCDabcdefghijkl")
        two = store.checkpoint(root, {"stage": 2, "final": True})
        assert len(two["files"][model.name]["parts"]) == 4
        model.write_bytes(b"xxxxxxxx")
        with self.assertRaisesRegex(storage.StorageError, "превысит лимит"):
            store.checkpoint(root, {"stage": 3})
        assert store.pointer["latest"] == two
        storage.recover(REPO, "main", "fallback", self.temp / "recovered")
        assert (self.temp / "recovered" / model.name).read_bytes() == b"ABCDabcdefghijkl"


    def test_incomplete_upload_keeps_last_pointer_and_competing_writer_fails(self):
        gh, store = self.mock_store()
        store.start("conflict", "versions")
        root = self.temp / "out"
        root.mkdir()
        model = root / "model"
        model.write_bytes(b"verified")
        first = store.checkpoint(root, {"stage": 1})
        competitor = storage.Store(REPO, "main", "a-token")
        competitor.start("conflict", "versions")
        with self.assertRaisesRegex(storage.Conflict, "resume"):
            storage.Store(REPO, "main", "a-token").start("conflict", "different-settings")
        gh.bad_release_readback = True
        model.write_bytes(b"unverified")
        with self.assertRaisesRegex(storage.StorageError, "не пройден"):
            store.checkpoint(root, {"stage": 2})
        assert store.pointer["latest"] == first
        assert store._read_json(gh.head, store.pointer_path)["latest"] == first
        gh.bad_release_readback = False
        last = store.checkpoint(root, {"stage": 2})
        assert last != first
        with self.assertRaisesRegex(storage.Conflict, "resume"):
            competitor.checkpoint(root, {"stage": 2})


    def test_preflight_honors_protected_ref(self):
        gh, store = self.mock_store()
        original = gh.head
        gh.reject_patch = True
        with self.assertRaisesRegex(storage.Conflict, "правила ветки"):
            store.start("protected", "versions")
        assert gh.head == original
        assert gh.release is None
