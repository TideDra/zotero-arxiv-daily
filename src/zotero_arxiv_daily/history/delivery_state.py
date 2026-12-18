"""One writer per local directory. Hosted runs also share an Actions concurrency group."""
from contextlib import contextmanager
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess
import tempfile

BRANCH = "arxiv-delivery-state"


def digest(key, text):
    return hmac.new(key.encode(), text.encode(), hashlib.sha256).hexdigest()


class Store:
    def __init__(self, folder, key, publish=lambda: None):
        self.file = Path(folder) / "delivery.json"
        self.key = key
        self.publish = publish
        self.failed = False
        self.check_current = getattr(publish, "check_current", lambda: None)

    def read(self):
        if self.failed:
            raise RuntimeError("Unconfirmed publication. Reopen the authoritative ledger.")
        try:
            contents = self.file.read_text()
        except FileNotFoundError:
            if self.file.is_symlink() or getattr(self.publish, "initialized", False) is True:
                raise RuntimeError("Expected ledger missing")
            return {"version": 1, "days": {}, "start": None}
        envelope = json.loads(contents)
        data = envelope["data"]
        if not hmac.compare_digest(envelope["mac"], digest(self.key, data)):
            raise ValueError("Wrong STATE_KEY or corrupted ledger")
        state = json.loads(data)
        if state["version"] != 1 or not isinstance(state["days"], dict):
            raise ValueError("Unsupported ledger")
        return state

    def save(self, state):
        data = json.dumps(state, sort_keys=True, separators=(",", ":"))
        with tempfile.NamedTemporaryFile(mode="w", dir=self.file.parent, delete=False) as tmp:
            json.dump({"data": data, "mac": digest(self.key, data)}, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, self.file)
        self.failed = True
        self.publish()
        self.failed = False


@contextmanager
def local_store(directory, key):
    import fcntl

    path = Path(directory)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (path / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield Store(path, key)


def branch_store(folder, remote, token):
    # No credentials in the URL, git config on disk, or command arguments.
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if token:
        auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.extraHeader",
                   GIT_CONFIG_VALUE_0="Authorization: Basic " + auth)

    def git(*args):
        return subprocess.run(["git", *args], cwd=folder, env=env,
                              check=True, capture_output=True, text=True).stdout.strip()

    ref = "refs/heads/" + BRANCH
    git("init", "-q", "-b", BRANCH)
    git("remote", "add", "origin", remote)

    def tip():
        output = git("ls-remote", "--heads", "origin", ref)
        if not output:
            return None
        fields = output.split()
        if len(fields) != 2 or fields[1] != ref:
            raise ValueError("Unexpected state branch response")
        return fields[0]

    expected = tip()

    def check_current():
        if tip() != expected:
            raise RuntimeError("State branch changed during delivery. Reload before retrying.")

    if expected:
        git("fetch", "--depth=1", "origin", ref)
        if git("ls-tree", "--name-only", "FETCH_HEAD") != "delivery.json":
            raise ValueError("Unexpected state branch contents")
        if git("rev-parse", "FETCH_HEAD") != expected:
            raise RuntimeError("State branch changed during fetch")
        git("update-ref", "HEAD", "FETCH_HEAD")
        # Read only the data blob, never check out remote scripts or symlinks.
        (Path(folder) / "delivery.json").write_text(git("show", "HEAD:delivery.json"))

    def publish():
        nonlocal expected
        check_current()
        git("add", "delivery.json")
        git("-c", "user.name=github-actions[bot]", "-c",
            "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-qm", "Record arXiv coverage")
        new_tip = git("rev-parse", "HEAD")
        try:
            git("push", "origin", "HEAD:" + ref)
        except subprocess.CalledProcessError:
            if tip() != new_tip:
                raise RuntimeError("State push failed. Check SMTP and ledger before retrying.") from None

        expected = new_tip
        publish.initialized = True

    publish.check_current = check_current
    publish.initialized = bool(expected)
    return publish


@contextmanager
def open_store(directory, key):
    token = os.environ.pop("DELIVERY_TOKEN", "")
    if not key or not key.strip():
        raise ValueError("Set a stable private STATE_KEY")
    if os.getenv("GITHUB_ACTIONS") != "true":
        with local_store(directory, key) as store:
            yield store
        return
    if not token:
        raise ValueError("Missing DELIVERY_TOKEN")
    url = f'{os.environ["GITHUB_SERVER_URL"]}/{os.environ["GITHUB_REPOSITORY"]}.git'
    with tempfile.TemporaryDirectory() as folder:
        yield Store(folder, key, branch_store(folder, url, token))
