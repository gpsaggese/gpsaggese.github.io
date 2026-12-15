#!/usr/bin/env bash
# """
# Put every artifact the tests need in the right place, in one command.
#
# > ./fetch_artifacts.sh          # find or download what is missing
# > ./fetch_artifacts.sh --with-m4-stores  # also fetch the 1.6 GB M4 stores
# > ./fetch_artifacts.sh --no-download   # use only what is already on disk
# > ./fetch_artifacts.sh --copy   # real copies instead of symlinks
#
# Large binaries are not in git, because the class rules forbid them, so a
# fresh clone needs three things. This script finds each one, checks it against
# its recorded sha256, and unpacks it where the code looks for it.
#
#   what                       size    where it ends up
#   KRvK Syzygy tables         8 KB    data/syzygy/ and milestone2/inputs/tablebases/
#   M1 checkpoint store        66 MB   runs/ and milestone2/inputs/m1_original/runs
#   M4 checkpoint stores       1.6 GB  milestone4/experiments/<stage>/store/
#
# The M4 stores are the only thing not fetched by default: they are 1.6 GB and
# nothing in the test suite needs them, so they wait for --with-m4-stores. An
# absent store costs test skips, never failures. --with-m4-stores also needs
# the Drive folder to be readable without signing in; if it is not, Google
# serves a sign-in page instead of the archive, which this script detects and
# refuses rather than unpacking.
#
# Two notes on the layout, which this script also repairs:
# - the tables are needed twice, because `caaf_chess.py` resolves them next to
#   its own file and `milestone3/` vendors its own copy of that module
# - `milestone3/inputs` is a committed symlink to `../milestone2/inputs`, so it
#   dangles until `milestone2/inputs/` exists; creating that directory fixes it
#
# After this, run `./run_all_tests.sh`.
# """

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR" || exit 1

DOWNLOAD=1
USE_SYMLINK=1
WITH_M4=0
for arg in "$@"; do
    case "$arg" in
        --no-download) DOWNLOAD=0 ;;
        --copy) USE_SYMLINK=0 ;;
        --with-m4-stores) WITH_M4=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

if [[ -t 1 ]]; then
    B=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; N=$'\033[0m'
else
    B=""; GREEN=""; YELLOW=""; RED=""; N=""
fi
is_gzip() {
    # A gzip member starts with 1f 8b. Google serves an HTML sign-in or
    # virus-scan page with a 200, so a successful download is not proof.
    [[ "$(od -An -tx1 -N2 "$1" 2>/dev/null | tr -d ' \n')" == "1f8b" ]]
}
hr() { printf '%s\n' "----------------------------------------------------------------------"; }
banner() { echo; hr; echo "${B}$1${N}"; hr; }
ok()   { echo "  ${GREEN}$1${N}"; }
warn() { echo "  ${YELLOW}$1${N}"; }
bad()  { echo "  ${RED}$1${N}"; }

# The M1 archive, as published in the project's Google Drive folder, under
# `m1_think/`. The sha256 is the one in that folder's README.txt. Drive keeps a
# file's id across moves and renames, so this id stays correct even though the
# file has since been renamed and moved.
M1_SHA256="d63ef2d94a695280cffa1896bbe201e0f2d3f79def9b90751801c6f09e3a7172"
M1_DRIVE_ID="1TZZneyZp02Sxwi2Vef-QcVunpkcWPkqI"
M1_FOLDER_URL="https://drive.google.com/drive/folders/1LUvrqmsK3RAW-YqEDqNxw_61YBbmCBMZ"

# The 8 M4 stage archives, in the project's `caaf_m4_archive` Drive folder.
# Their sha256 are committed in milestone4/STORE_ARCHIVES.sha256, which is what
# this script checks every download against before unpacking it. bash 3.2, the
# version macOS ships, has no associative arrays, so this is a case statement.
M4_FOLDER_URL="https://drive.google.com/drive/folders/1GuxHvTi1YtvrFW7CQj5cy7eziexwoDyA"
m4_drive_id() {
    case "$1" in
        m4_scaffold_ab_v1)    echo "11C3sX4gywV_ttecKoVDTSeRbaZ1Ij_Bv" ;;
        m4_scaffold_pilot_v1) echo "19Q1b7Pf7GWnVGl2sP0Ycd6qrL8n1xlW7" ;;
        m4_scaffold_pilot_v2) echo "1KABjluaMENcS1Sbk9NBLk02BGxJ8aIlH" ;;
        m4_sokoban_blame_v1)  echo "1a6Ld-NYcbGHfRwvPuD91MfDD9ULrjib2" ;;
        m4_sokoban_blame_v1b) echo "1FMXWWGSzAiPo4CsIhdfoF-TEF9M7OW-z" ;;
        m4_sokoban_pilot_v1)  echo "12QrKoEiqPcnUqcuXk_Moz7Twj-sXGkyH" ;;
        m4_sokoban_pilot_v2)  echo "1OagvLMmsI9oEy2vFKthqsY8397BbwPHh" ;;
        m4_sokoban_runs_v1)   echo "1wgePY85O_3ITCgcL5rhjcol1mr_u2Yde" ;;
        *) echo "" ;;
    esac
}
M1_NAMES=(
    "milestone2/inputs/archive/m1_runs.tar.gz"
    "m1_runs.tar.gz"
    "MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures.M1_runs.tar.gz"
    "$HOME/Downloads/MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures.M1_runs.tar.gz"
    "$HOME/Downloads/m1_runs.tar.gz"
)

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# Place $2 so that it holds the contents of directory $1, by symlink or copy.
place_dir() {
    local target="$1" link="$2" rel="$3"
    [[ -e "$link" ]] && return 0
    mkdir -p "$(dirname "$link")"
    if [[ "$USE_SYMLINK" == "1" ]] && ln -s "$rel" "$link" 2>/dev/null; then
        ok "linked $link -> $rel"
    else
        cp -R "$target" "$link" && ok "copied into $link"
    fi
}

# #############################################################################
# 1. Directories
# #############################################################################

banner "1. DIRECTORIES"
mkdir -p "$PROJECT_DIR/data/syzygy" "$PROJECT_DIR/milestone2/inputs"
ok "data/syzygy and milestone2/inputs exist"
if [[ -d "$PROJECT_DIR/milestone3/inputs" ]]; then
    ok "milestone3/inputs resolves (symlink to ../milestone2/inputs)"
else
    warn "milestone3/inputs still does not resolve; check the symlink"
fi

# #############################################################################
# 2. KRvK Syzygy tables (8 KB)
# #############################################################################

banner "2. KRvK SYZYGY TABLES (8 KB)"
if [[ -f "$PROJECT_DIR/data/syzygy/KRvK.rtbz" ]]; then
    ok "data/syzygy: already here"
elif [[ "$DOWNLOAD" == "1" ]]; then
    if bash "$PROJECT_DIR/data/fetch_tablebases.sh" 2>&1 | sed 's/^/  /'; then
        ok "data/syzygy: fetched"
    else
        warn "data/syzygy: fetch failed (no network, or the host is blocked)"
        warn "  get KRvK.rtbw and KRvK.rtbz by hand into data/syzygy/ from"
        warn "  https://tablebase.lichess.ovh/tables/standard"
    fi
else
    warn "data/syzygy: absent (--no-download given)"
fi
# M3 and M4 read them through milestone3's vendored copy of caaf_chess.py.
if [[ -f "$PROJECT_DIR/data/syzygy/KRvK.rtbz" ]]; then
    mkdir -p "$PROJECT_DIR/milestone2/inputs/tablebases"
    cp -n "$PROJECT_DIR/data/syzygy"/KRvK.rtb? \
        "$PROJECT_DIR/milestone2/inputs/tablebases/" 2>/dev/null
    ok "milestone2/inputs/tablebases: in place (used by M3 and M4)"
fi

# #############################################################################
# 3. M1 checkpoint store (66 MB archive, 218 MB unpacked)
# #############################################################################

banner "3. M1 CHECKPOINT STORE (66 MB)"
if [[ -d "$PROJECT_DIR/runs/m1_think" ]]; then
    ok "runs/: already unpacked"
else
    ARCHIVE=""
    for candidate in "${M1_NAMES[@]}"; do
        [[ -f "$candidate" ]] && { ARCHIVE="$candidate"; break; }
    done
    if [[ -n "$ARCHIVE" ]]; then
        ok "found a local archive: $ARCHIVE"
    elif [[ "$DOWNLOAD" == "1" ]]; then
        echo "  downloading from Google Drive (66 MB)..."
        ARCHIVE="$PROJECT_DIR/m1_runs.tar.gz"
        if ! curl -fL --progress-bar \
            "https://drive.usercontent.google.com/download?id=${M1_DRIVE_ID}&export=download&confirm=t" \
            -o "$ARCHIVE"; then
            warn "download failed"
            ARCHIVE=""
        fi
    fi
    if [[ -z "$ARCHIVE" ]]; then
        warn "runs/: absent. Download the archive by hand from"
        warn "  $M1_FOLDER_URL"
        warn "  put it in this directory and re-run this script."
    else
        echo "  checking sha256..."
        GOT="$(sha256_of "$ARCHIVE")"
        if [[ "$GOT" != "$M1_SHA256" ]]; then
            bad "sha256 mismatch; refusing to unpack"
            bad "  want $M1_SHA256"
            bad "  got  $GOT"
        else
            ok "sha256 matches"
            # macOS tar writes xattr keywords that GNU tar warns about; the
            # warning is harmless and only clutters the output.
            tar -xzf "$ARCHIVE" -C "$PROJECT_DIR" \
                2> >(grep -v "Ignoring unknown extended header" >&2) \
                && ok "unpacked into runs/"
        fi
    fi
fi
# M2 reads the untouched M1 store from its own path.
if [[ -d "$PROJECT_DIR/runs/m1_think" ]]; then
    place_dir "$PROJECT_DIR/runs" \
        "$PROJECT_DIR/milestone2/inputs/m1_original/runs" "../../../runs"
fi

# #############################################################################
# 4. M4 checkpoint stores (1.6 GB, 8 archives)
# #############################################################################

banner "4. M4 CHECKPOINT STORES (1.6 GB, 8 ARCHIVES)"
SUMS="$PROJECT_DIR/milestone4/STORE_ARCHIVES.sha256"
if [[ ! -f "$SUMS" ]]; then
    warn "milestone4/STORE_ARCHIVES.sha256 not found; skipping"
else
    FOUND=0; MISSING=0
    while read -r want name; do
        [[ -z "${name:-}" ]] && continue
        stage="${name%_store_ledger.tar.gz}"
        if [[ -d "$PROJECT_DIR/milestone4/experiments/$stage/store" ]]; then
            ok "$stage: store already unpacked"
            FOUND=$((FOUND + 1)); continue
        fi
        archive=""
        for candidate in "$PROJECT_DIR/$name" "$PROJECT_DIR/milestone4/$name" \
                         "$HOME/Downloads/$name"; do
            [[ -f "$candidate" ]] && { archive="$candidate"; break; }
        done
        downloaded=""
        if [[ -z "$archive" && "$WITH_M4" == "1" && "$DOWNLOAD" == "1" ]]; then
            id="$(m4_drive_id "$stage")"
            if [[ -z "$id" ]]; then
                warn "$stage: no Drive id recorded; fetch it by hand"
            else
                echo "  $stage: downloading from Google Drive..."
                tmp="$PROJECT_DIR/$name"
                if ! curl -fL --progress-bar \
                    "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t" \
                    -o "$tmp"; then
                    warn "$stage: download failed"
                    rm -f "$tmp" 2>/dev/null || :
                elif ! is_gzip "$tmp"; then
                    # A 200 with HTML: Google wants a signed-in session.
                    bad "$stage: Drive returned a web page, not an archive"
                    warn "  the folder is not readable without signing in, so an"
                    warn "  unauthenticated download lands on a Google sign-in page."
                    warn "  Ask the owner to share it with \"anyone with the link\", or"
                    warn "  download it yourself while signed in from"
                    warn "  $M4_FOLDER_URL"
                    warn "  put it in this directory, and re-run this script."
                    rm -f "$tmp" 2>/dev/null || :
                else
                    archive="$tmp"; downloaded="$tmp"
                fi
            fi
        fi
        if [[ -z "$archive" ]]; then
            MISSING=$((MISSING + 1)); continue
        fi
        got="$(sha256_of "$archive")"
        if [[ "$got" != "$want" ]]; then
            bad "$stage: sha256 mismatch, not unpacked"
            bad "  want $want"
            bad "  got  $got"
            # Never leave a bad download behind: the next run would find it as
            # a local archive and fail the same way for ever.
            if [[ -n "$downloaded" ]]; then
                rm -f "$downloaded" 2>/dev/null || :
                warn "  removed the bad download"
            fi
            MISSING=$((MISSING + 1)); continue
        fi
        # Choose the extraction root from the archive's own first entry, rather
        # than assuming a layout.
        first="$(tar -tzf "$archive" | head -1)"
        case "$first" in
            experiments/*) root="$PROJECT_DIR/milestone4" ;;
            milestone4/*)  root="$PROJECT_DIR" ;;
            # The published archives hold `<stage>/store/...`, so they unpack
            # one level further down, into `milestone4/experiments/`.
            "$stage"/*)    root="$PROJECT_DIR/milestone4/experiments" ;;
            *) warn "$stage: unexpected layout ($first); unpack it by hand"; continue ;;
        esac
        tar -xzf "$archive" -C "$root" \
            2> >(grep -v "Ignoring unknown extended header" >&2) \
            && ok "$stage: unpacked" && FOUND=$((FOUND + 1))
    done < "$SUMS"
    if [[ "$MISSING" -gt 0 ]]; then
        warn "$MISSING of 8 stage stores absent"
        warn "  these are only needed to re-run the M4 reports; every published"
        warn "  report and manifest is already in git, and an absent store"
        warn "  costs test skips, never failures."
        warn "  To fetch them (1.6 GB): ./fetch_artifacts.sh --with-m4-stores"
        warn "  Or by hand from $M4_FOLDER_URL"
        warn "  docs/milestone4.md, section \"Evidence\", covers rebuilding the"
        warn "  reports from them with no API calls."
    fi
fi

# #############################################################################
# Summary
# #############################################################################

banner "SUMMARY"
check() {
    if [[ -e "$2" ]]; then printf '  %-46s %sready%s\n' "$1" "$GREEN" "$N"
    else printf '  %-46s %sabsent%s\n' "$1" "$YELLOW" "$N"; fi
}
check "KRvK tables, M1    (data/syzygy)" "$PROJECT_DIR/data/syzygy/KRvK.rtbz"
check "KRvK tables, M3/M4 (milestone2/inputs)" "$PROJECT_DIR/milestone2/inputs/tablebases/KRvK.rtbz"
check "M1 store           (runs/)" "$PROJECT_DIR/runs/m1_think"
check "M1 store, M2 copy  (m1_original)" "$PROJECT_DIR/milestone2/inputs/m1_original/runs"
check "M4 stores          (experiments/*/store)" "$PROJECT_DIR/milestone4/experiments/m4_sokoban_runs_v1/store"
echo
echo "Next: ./run_all_tests.sh"
