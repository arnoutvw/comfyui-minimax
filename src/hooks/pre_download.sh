# shellcheck shell=bash
# pre_download hook for comfyui-minimax (CONTRACTS.md section 7).
# No shebang on purpose: this file is SOURCED, never executed.
#
# SOURCED by /comfyui-runtime/src/start.sh immediately before the provisioner,
# with TEMPLATE_DIR, COMFYUI_DIR, PERSIST_ROOT exported and report_warn in
# scope. Sourcing rules: no `exit`, no `set -e`, runs on EVERY boot and must
# be idempotent, own errors handled here (a nonzero return only warns).
#
# OpenRouter volume-copy cleanup, ported from the pre-migration
# src/start.sh:160-175. ComfyUI-Openrouter_node (the OpenRouterNode inside
# the Auto Prompt subgraph) is baked into the image. Earlier tags cloned it
# onto the network volume instead, which extra_model_paths.yaml adds to
# ComfyUI's custom_nodes search path additively, so a volume carried over
# from one of those tags still holds a second copy, and two copies register
# the same NODE_CLASS_MAPPINGS twice. Drop the volume copy whenever the
# image ships the pack itself. Idempotent by construction: the rm arm needs
# both dirs to exist, and once the volume copy is gone it never re-fires.
OPENROUTER_DIR="$PERSIST_ROOT/custom_nodes/ComfyUI-Openrouter_node"
if [ -d "$COMFYUI_DIR/custom_nodes/ComfyUI-Openrouter_node" ]; then
    if [ -d "$OPENROUTER_DIR" ]; then
        echo "🧹 ComfyUI-Openrouter_node is baked into the image; removing the older network-volume copy"
        rm -rf "$OPENROUTER_DIR"
    fi
else
    echo "⚠️  ComfyUI-Openrouter_node is missing from the image; the Auto Prompt workflows will open with a red node."
    report_warn "ComfyUI-Openrouter_node is missing from the image; the Auto Prompt workflows will show a red node"
fi

# CivitAI-only diffusion checkpoints (CONTRACTS.md section 7). The runtime's
# CivitAI ID downloader (civitai_downloads.sh) only writes into
# models/checkpoints and models/loras; these two files must land in
# models/diffusion_models for the DaSiWa and Moody F2K loaders to find them,
# so the template fetches them here. Both are gated on their owning flag, so
# a clean pod never contacts civitai and boot is unaffected either way:
# a failed fetch or a missing token only warns.
#
# Token: CIVITAI_TOKEN is the runtime's canonical name; civitai_env.sh maps
# CIVITAI_API_KEY onto it and then UNSETS CIVITAI_API_KEY (start.sh sources it
# before the provisioner), so the hook sees the uppercase API spelling only on
# boots where that mapping is skipped, and never the lowercase one — customers
# keep `civitai_token` saved in RunPod template configs (it is the spelling the
# README documents), so it is accepted here directly. Civitai gates these
# files behind login; without any token the endpoint returns HTTP 401.
civitai_fetch() {
    # $1 = models subdir, $2 = exact filename, $3 = civitai version ID,
    # $4 = floor in MB, $5 = owning flag name
    local subdir="$1" filename="$2" version_id="$3" floor_mb="$4" flag="$5"
    local flag_val dest tmp floor_bytes token
    flag_val="$(printenv "$flag" 2>/dev/null || true)"
    case "$flag_val" in
        ""|"0"|"false"|"FALSE"|"False") return 0 ;;
    esac
    floor_bytes=$((floor_mb * 1024 * 1024))
    if [ -f "$PERSIST_ROOT/models/$subdir/$filename" ]; then
        local have
        have=$(wc -c < "$PERSIST_ROOT/models/$subdir/$filename")
        if [ "$have" -ge "$floor_bytes" ]; then
            return 0
        fi
        echo "🧹 civitai model $filename exists but is below the ${floor_mb}MB floor; re-fetching"
    fi
    token="${CIVITAI_TOKEN:-}"
    if [ -z "$token" ]; then token="${civitai_token:-}"; fi
    if [ -z "$token" ]; then token="${CIVITAI_API_KEY:-}"; fi
    if [ -z "$token" ]; then
        echo "⚠️  $flag is enabled and $filename needs civitai, but no token is set."
        report_warn "$flag enabled but CIVITAI_TOKEN (or CIVITAI_API_KEY) is unset; $filename stays missing until a civitai version $version_id download succeeds"
        return 0
    fi
    mkdir -p "$PERSIST_ROOT/models/$subdir"
    dest="$PERSIST_ROOT/models/$subdir/$filename"
    tmp="$dest.partial.$$"
    echo "⬇️  civitai: $filename (version $version_id)"
    if ! curl -fL --retry 3 --connect-timeout 20 \
        "https://civitai.com/api/download/models/$version_id?token=$token" \
        -o "$tmp"; then
        rm -f "$tmp"
        echo "⚠️  civitai download failed for $filename (version $version_id)"
        report_warn "civitai download failed for $filename; the loader will show a red node until the file is present"
        return 0
    fi
    local got
    if [ -f "$tmp" ]; then got=$(wc -c < "$tmp"); else got=0; fi
    if [ "$got" -lt "$floor_bytes" ]; then
        rm -f "$tmp"
        echo "⚠️  civitai download for $filename is undersized (${got} bytes, floor ${floor_bytes}); discarded"
        report_warn "civitai download for $filename undersized (${got} bytes); discarded, loader stays red"
        return 0
    fi
    mv "$tmp" "$dest"
    echo "✅ civitai: $filename installed to models/$subdir/"
}

# DaSiWa MythicAlchemy (download_dasiwa_h3 — DaSiWa Hybrid v4 Turbo int8)
civitai_fetch "diffusion_models" \
    "dasiwa_minimax_h3_ref2va_v4_pruned_turbo_int8.safetensors" \
    3392061 19500 download_dasiwa_h3
# Moody F2K Edit (download_flux2_klein — Moody Desire Mix v3)
civitai_fetch "diffusion_models" \
    "moody-desire-v3.1_00001_.safetensors" \
    3063794 16000 download_flux2_klein
