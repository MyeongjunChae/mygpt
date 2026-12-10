"""Safely import a public repository as training text."""

from __future__ import annotations

import os
import re
import shutil
import subprocess

from . import paths
from .console import say
from .data import collect_repo_text, detect_license

GH_URL = re.compile(r"^https://([A-Za-z0-9.-]+)/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")


def allowed_hosts(extra=()) -> set[str]:
    env = [h for h in os.environ.get("MYGPT_GIT_HOSTS", "").split(",") if h.strip()]
    return {"github.com"} | {h.strip().lower() for h in [*env, *(extra or [])]}


def parse_github_url(url: str, extra_hosts=()) -> tuple[str, str, str]:
    match = GH_URL.match(url.strip())
    if not match:
        raise SystemExit(
            "repository URL must look like https://host/owner/repo "
            "(never put an account or token in the URL)"
        )
    host, owner, repo = match.group(1).lower(), match.group(2), match.group(3)
    if owner in (".", "..") or repo in (".", ".."):
        raise SystemExit("invalid owner/repository name")
    if host not in allowed_hosts(extra_hosts):
        raise SystemExit(
            f"host not allowed: {host} — pass --allow-host {host} if you trust it"
        )
    return host, owner, repo


def run_ingest(args) -> str:
    host, owner, repo = parse_github_url(args.url, args.allow_host)
    if not shutil.which("git"):
        raise SystemExit("git is required (install it and try again)")
    name = f"{owner}__{repo}" if host == "github.com" else f"{host}__{owner}__{repo}"
    dest = os.path.join(paths.DATA_DIR, "github", name)
    if os.path.isdir(os.path.join(dest, ".git")):
        say(f"already cloned -> updating: {dest}")
        subprocess.run(["git", "-C", dest, "pull", "--ff-only", "--depth", "1"], check=False)
    else:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        say(f"shallow clone: {host}/{owner}/{repo}")
        result = subprocess.run(
            ["git", "clone", "--depth", "1", "--", f"https://{host}/{owner}/{repo}.git", dest]
        )
        if result.returncode != 0:
            raise SystemExit("clone failed — check the URL, access rights, VPN/certificates")

    license_name = detect_license(dest)
    text, stats = collect_repo_text(dest, int(args.max_mb * 1_000_000), not args.keep_unicode)
    if not text:
        raise SystemExit("no code/document text found")
    out = os.path.join(paths.DATA_DIR, "github", f"{name}.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, out)
    top = sorted(
        ((key, value) for key, value in stats.items() if key.startswith(".") or key == "(no ext)"),
        key=lambda kv: -kv[1],
    )[:5]
    say(f"license: {license_name}")
    if not any(key in license_name for key in ("MIT", "Apache", "BSD", "Unlicense")):
        say("warning: not a permissive license — check terms before training or redistributing")
    say(
        f"files {stats['files']}, {len(text):,} chars (skipped {stats['skipped']}"
        + (", truncated by size cap" if stats.get("truncated") else "")
        + ")"
        + (
            " | " + ", ".join(f"{key} {value / 1000:.0f}K" for key, value in top)
            if top
            else ""
        )
    )
    say(
        f"saved: {out} (stays on this machine; its contents are not printed)\n"
        "note: a trained checkpoint can memorise source text — treat it like the original data.\n"
        f"next: mygpt train --data {out} --preset auto"
    )
    return out


__all__ = ["parse_github_url", "allowed_hosts", "run_ingest"]
