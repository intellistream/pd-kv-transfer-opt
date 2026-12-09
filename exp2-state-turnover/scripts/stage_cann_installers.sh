#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

runtime=/var/tmp/exp2-state-turnover-20261208/runtime
base="$runtime/cann-installers"
download="$base/artifacts"
private_home="$base/home"
install_root="$private_home/Ascend"
mkdir -p "$download" "$base/logs"
available=$(df -B1 --output=avail "$base" | tail -1)
if (( available < 55 * 1024**3 )); then
    printf 'Only %s B available for the installer route and reserve.\n' "$available" >&2
    exit 1
fi

uid=$(id -u nobody)
gid=$(id -g nobody)
install -d -m 0750 -o "$uid" -g "$gid" "$private_home" "$install_root" "$private_home/tmp"

run_as_installer() {
    setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs \
        env -i HOME="$private_home" PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$private_home/tmp" \
        ASCEND_TOOLKIT_HOME="$install_root/cann-9.1.0" ASCEND_HOME_PATH="$install_root/cann-9.1.0" \
        bash -c 'cd "$HOME"; exec bash "$@"' _ "$@"
}

get_installer() {
    local name="$1" size="$2" path
    path="$download/Ascend-cann-${name}_9.1.0_linux-aarch64.run"
    if [ ! -f "$path" ]; then
        curl -q --fail --silent --show-error --location --retry 2 --connect-timeout 15 --max-time 900 \
            -H 'Referer: https://www.hiascend.com/' \
            --output "$path.part" \
            "https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.1.0/${path##*/}"
        test "$(stat -c %s "$path.part")" = "$size"
        mv -- "$path.part" "$path"
    fi
    test "$(stat -c %s "$path")" = "$size"
    sha256sum -- "$path"
}

get_installer toolkit 1273956884
get_installer 910b-ops 2381223012
get_installer nnal 574078856

for item in toolkit 910b-ops nnal; do
    mark="$base/${item}.installed"
    if [ ! -e "$mark" ]; then
        printf '### installing %s in %s\n' "$item" "$install_root"
        run_as_installer "$download/Ascend-cann-${item}_9.1.0_linux-aarch64.run" \
            --quiet --install --install-path="$install_root" 2>&1 | tee "$base/logs/$item.log"
        touch "$mark"
    fi
done
find "$install_root" -maxdepth 4 \( -name set_env.sh -o -name libascendcl.so -o -name libhccl.so -o -name msprof \) -print
printf 'cann_install_dir=%s\n' "$install_root"
