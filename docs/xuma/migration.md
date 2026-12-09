# Migration to this repository (2026-12-09)

XUMA was developed in the Victory-Native repository (`github.com/Sr-0w/Victory-Native`), branch
`vulkan/xmem-windows`, next to earlier implementations (the Victory D3D12 tree, `docs/victory/`).
This repository holds XUMA alone.

## Source

* Snapshot: `vulkan/xmem-windows` at **`f468ef8b5ad69091cc814a89619ead25e0c8a4aa`** (2026-12-09,
  "Merge branch 'xuma/xlaudit': a wave's path, console against host"). It corresponds to commit
  **`13f4b1bbd49078b0edb43d22426a9b9a0a02fcd4`** here (same tree). Work committed on the old branch
  after `f468ef8b` is not here: carry it over as below.
* Paths are unchanged (`runtime/`, `docs/xuma/`), so patches apply as they are, except the bridge:
  `runtime/greenfield/wine/vkback-bridge/` is `runtime/greenfield/vkback-bridge/` here, and
  `runtime/greenfield/wine/codes.rs` is `runtime/greenfield/vkback-bridge/src/codes.rs` (renumbered:
  the Linux-only calls are gone). Patches to those paths are ported by hand (legacy removal,
  2026-12-09, branch `xuma/legacy-removal`).

## How it was made

1. History filtered to the files XUMA has at the snapshot (`git filter-repo --paths-from-file`:
   every path under `runtime/` and `docs/xuma/`, minus the exclusions below). Commits that touched
   none of them disappeared; the others keep their author, date and message.
2. Character names of the title in run reports and one commit message replaced by "the first / the
   second protagonist" (`--replace-text`, `--replace-message`).
3. Every blob and message of the result scanned for the title's name and identifiers, personal
   data, credentials, binaries and build folders: clean.
4. Each commit re-signed (same tree, parents, authors and dates; new SSH signature), since a
   rewrite drops the old signatures.
5. Then the import commit: root `CLAUDE.md`, `AGENTS.md`, `README.md`, `LICENSE`, `.gitignore`,
   this file, and the adjustments listed in its message.

Excluded (not XUMA, or not publishable):
* the Victory D3D12 tree (root `crates/`, `apps/`, `xtask/`, `greenfield/`, `scripts/`, `tests/`)
  and `docs/victory/`, `docs/README.md`;
* Boxon's Linux/Wine-era material: `runtime/README.md` (with `runtime/brand/readme/` and
  `runtime/brand/gen_readme_assets.py`), `runtime/docs/` except `asset-policy.md`,
  `runtime/scripts/boxon-steam-launch.sh`, `runtime/tools/`, and the Wine unix libraries
  `runtime/greenfield/wine/{umem-unix,umem-pe,vkback-unix}` (the in-process `vkback-bridge` and
  `wine/codes.rs`, which XUMA builds, stay);
* `docs/xuma/runs/img/` (frames of the title).

## Carrying later work over

While work continues on the old branch, port it with patches (paths are the same):

```sh
git remote add victory-native https://github.com/Sr-0w/Victory-Native.git
git fetch victory-native vulkan/xmem-windows
git switch -c carry/<topic> main
git format-patch --stdout f468ef8b..victory-native/vulkan/xmem-windows -- runtime docs/xuma \
    ':!runtime/README.md' ':!runtime/brand/readme' ':!runtime/brand/gen_readme_assets.py' \
    ':!runtime/docs/architecture.md' ':!runtime/docs/direct-vulkan-backend.md' \
    ':!runtime/docs/roadmap.md' ':!runtime/docs/view-heap-limit.md' \
    ':!runtime/docs/wave64-on-wave32.md' ':!runtime/scripts/boxon-steam-launch.sh' \
    ':!runtime/tools' ':!runtime/greenfield/wine/umem-unix' ':!runtime/greenfield/wine/umem-pe' \
    ':!runtime/greenfield/wine/vkback-unix' ':!docs/xuma/runs/img' \
  | git am -3 --committer-date-is-author-date -S
```

* `format-patch` skips merge commits and replays their branches' commits in order; conflicts stop
  `git am` (`git am --continue` after fixing). Changes to the old root `CLAUDE.md` / `AGENTS.md` are
  ported by hand (their text here differs in the repository paragraphs).
* Before pushing: build and test, and run the independence scan (title name, identifiers and
  character names, personal data, credentials, binaries, build folders) over the new commits.
* Then move the next base forward: the next carry starts from the last old-branch commit taken
  (write it in the merge or commit message), and once every agent works here, the old branch is
  frozen like the rest of Victory-Native.
