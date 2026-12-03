#!/bin/bash
# Inspect a built KíLín application and disk image on a native macOS host.
# This is a package smoke test, not a first-run model-installation test.
set -euo pipefail

if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--wheel" ]; }; then
    echo "Usage: bash tests/setup/check_macos_app.sh [--wheel]" >&2
    exit 2
fi

project_dir=$(cd "$(dirname "$0")/../.." && pwd)
app="$project_dir/dist/KíLín.app"
dmg="$project_dir/dist/KíLín.dmg"
launcher="$app/Contents/MacOS/KiLin"
uv="$app/Contents/Resources/uv"
plist="$app/Contents/Info.plist"

for path in "$launcher" "$uv" "$plist" "$dmg"; do
    if [ ! -f "$path" ]; then
        echo "Missing macOS distribution component: $path" >&2
        exit 1
    fi
done
if [ ! -x "$launcher" ] || [ ! -x "$uv" ]; then
    echo "The launcher and embedded uv must be executable." >&2
    exit 1
fi
if ! file -b "$uv" | grep -Eq '^Mach-O.*arm64'; then
    echo "Bundled uv must include native Apple Silicon code." >&2
    exit 1
fi
if grep -Eq '@KILIN_SPEC@|@KILIN_WHEEL_SHA@' "$launcher"; then
    echo "Unexpanded installer substitutions remain in the launcher." >&2
    exit 1
fi
bash -n "$launcher"
plutil -lint "$plist"
# Independently derive exact release identity from the source manifest.
checker="$project_dir/tests/setup/check_macos_version.py"
python3 -I "$checker" "$project_dir/pyproject.toml" "$app" "$@"
codesign --verify --deep --strict "$app"
hdiutil verify "$dmg" >/dev/null

mount_dir=$(mktemp -d "${TMPDIR:-/tmp}/kilin-smoke.XXXXXXXX")
mounted=0
cleanup() {
    status=$?
    trap - EXIT
    if [ "$mounted" -eq 1 ]; then
        hdiutil detach "$mount_dir" >/dev/null || status=1
    fi
    rmdir "$mount_dir" || status=1
    exit "$status"
}
trap cleanup EXIT
hdiutil attach "$dmg" -readonly -nobrowse -noautoopen -noverify \
    -mountpoint "$mount_dir" >/dev/null
mounted=1
if [ ! -f "$mount_dir/KíLín.app/Contents/MacOS/KiLin" ] || \
    [ ! -L "$mount_dir/Applications" ]; then
    echo "DMG is missing its application or Applications shortcut." >&2
    exit 1
fi
cmp "$uv" "$mount_dir/KíLín.app/Contents/Resources/uv"
cmp "$launcher" "$mount_dir/KíLín.app/Contents/MacOS/KiLin"
cmp "$plist" "$mount_dir/KíLín.app/Contents/Info.plist"
# The same launcher checksum must identify the wheel in the mounted app.
python3 -I "$checker" "$project_dir/pyproject.toml" \
    "$mount_dir/KíLín.app" "$@"
# Verify the signature of the actual distributed application as well.
codesign --verify --deep --strict "$mount_dir/KíLín.app"

printf 'Verified KíLín macOS app, signature and disk image.\n'
