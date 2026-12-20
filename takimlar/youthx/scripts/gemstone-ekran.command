#!/bin/bash
set -euo pipefail

# The USB network interface has a fixed MAC in the Gemstone gadget firmware.
usb_mac=02:12:34:56:78:9a
target=192.168.7.2
port=18443
interface=$(/sbin/ifconfig -a | /usr/bin/awk -v mac="$usb_mac" '
    /^[[:alnum:]]/ { sub(/:$/, "", $1); interface=$1 }
    $1=="ether" && tolower($2)==mac { print interface; exit }
')
if [[ -z "$interface" ]]; then
    echo 'Gemstone USB ağı bulunamadı. Güç/konsol USB-C bağlantısını kontrol edin.' >&2
    exit 1
fi
if [[ "${1:-}" == "--direct-url" ]]; then
    printf '%s\n' "https://$target:8443/vnc.html"
    exit
fi

# A private control socket keeps the tunnel scoped to this invocation.
control_dir=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/youthx-vnc.XXXXXXXX")
control="$control_dir/ssh"
cleanup() {
    /usr/bin/ssh -S "$control" -O exit gemstone >/dev/null 2>&1 || true
    /bin/rmdir "$control_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

/usr/bin/ssh -M -S "$control" -fNT -B "$interface" \
    -o BatchMode=yes -o ConnectTimeout=8 -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=3 -o ServerAliveCountMax=2 \
    -o HostName="$target" -L "127.0.0.1:$port:127.0.0.1:8443" gemstone

url="http://127.0.0.1:$port/vnc.html?autoconnect=1&resize=scale"
if [[ "${1:-}" == "--check" ]]; then
    /usr/bin/curl --noproxy '*' -fsS --max-time 5 -o /dev/null "$url"
    handshake=$(/usr/bin/curl --noproxy '*' -s --max-time 3 -o /dev/null -w '%{http_code}' \
        -H 'Connection: Upgrade' -H 'Upgrade: websocket' -H 'Sec-WebSocket-Version: 13' \
        -H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' -H 'Sec-WebSocket-Protocol: binary' \
        "http://127.0.0.1:$port/websockify" || true)
    if [[ "$handshake" != 101 ]]; then
        printf 'noVNC bağlantı denetimi başarısız oldu (HTTP %s).\n' "$handshake" >&2
        exit 1
    fi
    printf 'USB %s, noVNC HTTP 200 ve WebSocket 101\n' "$interface"
    exit
fi
/usr/bin/open "$url"
printf 'Gemstone masaüstü tarayıcıda açılıyor. Bağlantıyı kapatmak için bu pencerede Enter’a basın.\n'
read -r _
