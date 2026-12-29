#!/usr/bin/env sh
# Release download URL. Point LUFFY_RELEASE_URL at another release or mirror.
RELEASE_URL="${LUFFY_RELEASE_URL:-https://github.com/Anish540/luffy-kite-lang/releases/latest/download}"
ASSET_NAME="luffy-x86_64-unknown-linux-gnu.tar.gz"
INSTALL_DIR="${LUFFY_INSTALL_DIR:-$HOME/.local/bin}"

set -eu

if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
    echo "error: install curl or wget, then run this script again" >&2
    exit 1
fi
if ! command -v tar >/dev/null 2>&1; then
    echo "error: install tar, then run this script again" >&2
    exit 1
fi

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT HUP INT TERM

archive="$tmp_dir/$ASSET_NAME"
url="$RELEASE_URL/$ASSET_NAME"

echo "Downloading $url"
if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --output "$archive" "$url"
else
    wget -O "$archive" "$url"
fi

unpacked="$tmp_dir/unpacked"
mkdir -p "$unpacked"
tar -xzf "$archive" -C "$unpacked"

binary="$(find "$unpacked" -type f -name luffy -print | head -n 1)"
if [ -z "$binary" ]; then
    echo "error: the release archive does not contain a luffy binary" >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
install -m 0755 "$binary" "$INSTALL_DIR/luffy"
echo "Installed Luffy to $INSTALL_DIR/luffy"
case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        echo "Add $INSTALL_DIR to PATH, then open a new terminal:"
        echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
        ;;
esac
