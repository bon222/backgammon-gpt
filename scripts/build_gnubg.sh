#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Build GNU Backgammon 1.08.003 from the official GNU source on Apple-silicon macOS,
# headless, with its embedded Python = our Python 3.12. See docs/engine.md for why
# each flag is needed (every one of them fixes a build error we actually hit).
#
#   bash scripts/build_gnubg.sh
#
# Result: ~/.local/opt/gnubg/bin/gnubg   (bgpt/gnubg_oracle.py looks there first)
# Undo:   rm -rf ~/.local/opt/gnubg ~/.local/opt/gnubg-src
set -euo pipefail

VERSION=1.08.003
TARBALL=gnubg-release-${VERSION}-sources.tar.gz
SHA256=6f7d969b13cfff786fba90ff8cc5e5d564b97f4f0aa69afe4f3838f18c445979  # of the file we downloaded 2026-11-16
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DL="$REPO/third_party/gnubg/src"          # git-ignored
SRC="$HOME/.local/opt/gnubg-src"          # NO SPACES: libtool breaks on paths with spaces
PREFIX="$HOME/.local/opt/gnubg"
PY="$(readlink -f "$HOME/.local/bin/python3.12")"   # same Python as the project venv

# 1) Homebrew build dependencies (readline must be Homebrew's, not macOS libedit).
brew install glib pkgconf readline

# 2) Download from the official GNU mirror and check the checksum.
mkdir -p "$DL"
if [ ! -f "$DL/$TARBALL" ]; then
  curl -fSL -o "$DL/$TARBALL" "https://ftp.gnu.org/gnu/gnubg/$TARBALL"
fi
echo "$SHA256  $DL/$TARBALL" | shasum -a 256 -c -

# 3) Always build from a FRESH extract: 'make clean'/'distclean' delete the
#    pre-generated parser files, and macOS's bison 2.3 cannot regenerate them.
mkdir -p "$SRC"
rm -rf "$SRC/gnubg-$VERSION"
tar -xzf "$DL/$TARBALL" -C "$SRC"
cd "$SRC/gnubg-$VERSION"

# --enable-simd=neon SIMD_CFLAGS=" " : NEON is always on for arm64; clang rejects -mfpu=neon
# --disable-threads                  : avoids a ~10 ms thread-pool poll per move (250x faster)
# --without-gtk/--without-board3d    : headless; we only need the engine + Python
./configure --prefix="$PREFIX" --without-gtk --without-gtk3 --without-board3d \
  --disable-threads --with-python="$PY" --enable-simd=neon SIMD_CFLAGS=" " \
  CPPFLAGS="-I$(brew --prefix readline)/include" LDFLAGS="-L$(brew --prefix readline)/lib"
make -j8
make install

"$PREFIX/bin/gnubg" --version | head -1
echo "Built $PREFIX/bin/gnubg. Test with: uv run pytest tests/test_players.py -k gnubg"
