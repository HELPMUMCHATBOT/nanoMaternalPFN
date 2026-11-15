#!/usr/bin/env python3
"""Publish the *complete* measured C1-C6 artifacts, including binary files.

Run on the Mac that owns the two downloaded ZIPs. No AWS training or cloud
billing is initiated. Both input ZIPs have exact SHA-256 checksums.
The script adds every archive member under research/c1_c6_20261113/,
preserves the original ZIPs, refuses mismatched existing files, commits
only release paths, and pushes ONLY research/c1-c6-improvements.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "research/c1-c6-improvements"
DEST = ROOT / "research" / "c1_c6_20261113"
SOURCES = (
    ("c1_c6_completed_20261113_COMPLETE_MEASURED_BUNDLE.zip",
     "95506fb2945979d0b2e093b82379bd16f39cd57271d40ed2fec46c4f9e928568"),
    ("nanoMaternalPFN_C1_C6_Independently_Recomputed_Analysis.zip",
     "37b557e93a79cdb01d2e53af05694413b6fa71cadc7e92086a8749031f3b2976"),
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    hasher=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for b in iter(lambda:handle.read(1024*1024),b""):
            hasher.update(b)
    return hasher.hexdigest()


def git(*args):
    return subprocess.run(
        ["git",*args],cwd=ROOT,check=True,text=True,
        capture_output=True,
    ).stdout.strip()


def safe_write(target, data):
    target=Path(target)
    base=DEST.resolve()
    if not target.resolve().is_relative_to(base):
        raise RuntimeError("Unsafe release destination: "+str(target))
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha256_file(target)!=sha256_bytes(data):
            raise RuntimeError("Conflicting existing result; refusing overwrite: "+str(target))
        return False
    target.write_bytes(data)
    return True


def unpack_archive(archive_path, *, source_kind):
    count=0
    with zipfile.ZipFile(archive_path) as bundle:
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            posix=PurePosixPath(entry.filename)
            if posix.is_absolute() or ".." in posix.parts:
                raise RuntimeError("Unsafe ZIP member: "+entry.filename)
            if len(posix.parts)<1:
                raise RuntimeError("Empty ZIP member name")
            if source_kind=="measured":
                relative=Path(*posix.parts)
            else:
                # The independent archive uses report/, tables/, figures/
                # and scripts/. Keep that structure with no overwrites.
                relative=Path(*posix.parts)
            if safe_write(DEST/relative,bundle.read(entry)):
                count+=1
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads",type=Path,default=Path.home()/"Downloads")
    p.add_argument("--no-push",action="store_true",help="Commit locally without git push")
    a=p.parse_args()
    if git("branch","--show-current")!=BRANCH:
        p.error("Check out research/c1-c6-improvements first; main is protected")
    # Allow ignored artifacts/results data but never overwrite staged work.
    if git("diff","--cached","--name-only"):
        p.error("Existing staged changes: commit or unstage them first")
    inputs=[]
    for filename,expected in SOURCES:
        source=a.downloads/filename
        if not source.is_file():
            p.error("Missing downloaded ZIP: "+str(source))
        actual=sha256_file(source)
        if actual!=expected:
            p.error(f"SHA256 mismatch for {filename}: expected {expected}; got {actual}")
        inputs.append(source)
    added=0
    for source in inputs:
        kind="measured" if source.name.startswith("c1_c6") else "independent"
        added+=unpack_archive(source,source_kind=kind)
        # Also preserve both original full ZIP archives, byte for byte.
        if safe_write(DEST/"archives"/source.name,source.read_bytes()):
            added+=1
    print(f"Release files added: {added}; writing to {DEST.relative_to(ROOT)}")
    git("add","-f","--",str(DEST.relative_to(ROOT)))
    changes=git("diff","--cached","--name-only","--",str(DEST.relative_to(ROOT)))
    if not changes:
        print("Everything is already committed; no duplicate commit.")
    else:
        git("commit","-m","research: publish complete C1-C6 archives, models, PDF, figures and reproducibility code")
        print("Committed these files:\n"+changes)
    if not a.no_push:
        print("Pushing to origin/"+BRANCH)
        git("push","origin",BRANCH)
        print("PUBLISHED: "+git("rev-parse","HEAD"))
    else:
        print("Local commit created. Push later with: git push origin "+BRANCH)


if __name__=="__main__":
    main()
