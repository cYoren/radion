#!/usr/bin/env bash
# Install the built Linux Electron app for this user and add it to the app launcher.
#
# Build first:
#   python tools/bundle.py --target linux-x86_64
# Then:
#   scripts/install-desktop-linux.sh [dist/radion-linux-x86_64]
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-$HERE/dist/radion-linux-x86_64}"
if [ ! -x "$SRC/radion" ]; then
  echo "No built app at $SRC/radion. Build it first:" >&2
  echo "  python tools/bundle.py --target linux-x86_64" >&2
  exit 1
fi
DEST="${RADION_DESKTOP_INSTALL:-$HOME/.local/share/radion-desktop}"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"
mkdir -p "$DEST" "$APPS" "$ICONS/256x256/apps" "$ICONS/512x512/apps" "$ICONS/scalable/apps"
rm -rf "$DEST"
mkdir -p "$DEST"
cp -a "$SRC/." "$DEST/"
install -m 644 "$DEST/resources/app/assets/icon-256.png" "$ICONS/256x256/apps/radion.png"
install -m 644 "$DEST/resources/app/assets/icon-512.png" "$ICONS/512x512/apps/radion.png"
install -m 644 "$DEST/resources/app/assets/icon.svg" "$ICONS/scalable/apps/radion.svg"
cat > "$APPS/radion.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Radion
Comment=Open radion radiology workstation and agent harness
Exec=$DEST/radion %U
Icon=radion
Terminal=false
Categories=Science;MedicalSoftware;
StartupWMClass=radion-desktop
StartupNotify=true
EOF
chmod 644 "$APPS/radion.desktop"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS" >/dev/null 2>&1 || true
fi
echo "Installed Radion to $DEST"
echo "Launcher entry: $APPS/radion.desktop"
