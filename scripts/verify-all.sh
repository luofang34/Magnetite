#!/usr/bin/env bash
# Full verification pipeline:
#   1. Rust workspace tests (unit tests, SpaceWasm/Wasmi, Sail v0.17/rrs-lib, rustc_codegen_magnetite)
#      and the magnetite-bench harness (all backends agree; the MIR bridge agrees with LLVM on the
#      Rust probes; committed gap, parity and end-to-end tables are current)
#   2. Committed artifact, manifest, and Lean certificate match fresh CLI output byte-for-byte
#   3. Extraction drift check, Lean proof build, axiom audit, lean4lean recheck
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.elan/bin:$HOME/.cargo/bin:$PATH"

echo "==> Step 1/3: Running Rust workspace tests..."
(
  cd "$ROOT_DIR"
  cargo test --workspace
  # Run from inside the crate so its own `rust-toolchain.toml` applies.
  cd crates/magnetite-bench
  cargo test --release
)

echo ""
echo "==> Step 2/3: Checking committed artifact, manifest, and Lean certificate against CLI output..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
(
  cd "$ROOT_DIR"
  cargo run --quiet -p magnetite-cli -- compile clamp_u32 \
    --out-wasm "$TMP_DIR/clamp_u32.wasm" \
    --out-manifest "$TMP_DIR/clamp_u32.manifest.json" \
    --emit-cert "$TMP_DIR/SampleCert.lean" \
    --cert-ns Magnetite.Certificates.SampleCert
  cargo run --quiet -p magnetite-cli -- compile-rv32i clamp_u32 \
    --out-bin "$TMP_DIR/clamp_u32.rv32i.bin" \
    --out-elf "$TMP_DIR/clamp_u32.rv32i.elf" \
    --out-manifest "$TMP_DIR/clamp_u32.rv32i.manifest.json" \
    --emit-cert "$TMP_DIR/SampleRv32iCert.lean" \
    --cert-ns Magnetite.Certificates.SampleRv32iCert
  cargo run --quiet -p magnetite-cli -- compile-rv32i-v2 gcd_plus_one \
    --dump-ir "$TMP_DIR/gcd_plus_one.mni2" \
    --out-bin "$TMP_DIR/gcd_plus_one.rv32i.v2.bin" \
    --out-elf "$TMP_DIR/gcd_plus_one.rv32i.v2.elf" \
    --out-manifest "$TMP_DIR/gcd_plus_one.rv32i.v2.manifest.json" \
    --emit-cert "$TMP_DIR/SampleRv32iV2Cert.lean" \
    --cert-ns Magnetite.Certificates.SampleRv32iV2Cert \
    --out-boot-img "$TMP_DIR/gcd_plus_one.rv32i.v2.boot.bin" \
    --out-boot-manifest "$TMP_DIR/gcd_plus_one.rv32i.v2.boot.manifest.json" \
    --emit-boot-cert "$TMP_DIR/SampleRv32iV2BootCert.lean" \
    --boot-cert-ns Magnetite.Certificates.SampleRv32iV2BootCert
  cargo run --quiet -p magnetite-cli -- compile-rv32i-v2 \
    --in-ir "$TMP_DIR/gcd_plus_one.mni2" \
    --out-bin "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.bin" \
    --out-elf "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.elf" \
    --out-manifest "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.manifest.json" \
    --emit-cert "$TMP_DIR/from_ir/SampleRv32iV2Cert.lean" \
    --cert-ns Magnetite.Certificates.SampleRv32iV2Cert \
    --out-boot-img "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.boot.bin" \
    --out-boot-manifest "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.boot.manifest.json" \
    --emit-boot-cert "$TMP_DIR/from_ir/SampleRv32iV2BootCert.lean" \
    --boot-cert-ns Magnetite.Certificates.SampleRv32iV2BootCert
  cargo run --quiet -p magnetite-cli -- compile-rv32i-v2 u64_mem_mix \
    --out-bin "$TMP_DIR/u64_mem_mix.rv32i.v2.bin" \
    --out-elf "$TMP_DIR/u64_mem_mix.rv32i.v2.elf" \
    --out-manifest "$TMP_DIR/u64_mem_mix.rv32i.v2.manifest.json" \
    --emit-cert "$TMP_DIR/SampleRv32iV2MemCert.lean" \
    --cert-ns Magnetite.Certificates.SampleRv32iV2MemCert
  cargo run --quiet -p magnetite-cli -- compile-rv32i-v2 fib_rec \
    --out-bin "$TMP_DIR/fib_rec.rv32i.v2.bin" \
    --out-elf "$TMP_DIR/fib_rec.rv32i.v2.elf" \
    --out-manifest "$TMP_DIR/fib_rec.rv32i.v2.manifest.json" \
    --emit-cert "$TMP_DIR/SampleRv32iV2RecCert.lean" \
    --cert-ns Magnetite.Certificates.SampleRv32iV2RecCert
  cargo run --quiet -p magnetite-cli -- compile-wasm-v2 gcd_plus_one \
    --dump-ir "$TMP_DIR/wasm_ir/gcd_plus_one.mni2" \
    --out-wasm "$TMP_DIR/gcd_plus_one.v2.wasm" \
    --out-manifest "$TMP_DIR/gcd_plus_one.v2.wasm.manifest.json" \
    --emit-cert "$TMP_DIR/SampleWasmV2Cert.lean" \
    --cert-ns Magnetite.Certificates.SampleWasmV2Cert
  cargo run --quiet -p magnetite-cli -- compile-wasm-v2 \
    --in-ir "$TMP_DIR/wasm_ir/gcd_plus_one.mni2" \
    --out-wasm "$TMP_DIR/from_ir/gcd_plus_one.v2.wasm" \
    --out-manifest "$TMP_DIR/from_ir/gcd_plus_one.v2.wasm.manifest.json" \
    --emit-cert "$TMP_DIR/from_ir/SampleWasmV2Cert.lean" \
    --cert-ns Magnetite.Certificates.SampleWasmV2Cert
  cargo run --quiet -p magnetite-cli -- compile-wasm-v2 u64_mem_mix \
    --out-wasm "$TMP_DIR/u64_mem_mix.v2.wasm" \
    --out-manifest "$TMP_DIR/u64_mem_mix.v2.wasm.manifest.json" \
    --emit-cert "$TMP_DIR/SampleWasmV2MemCert.lean" \
    --cert-ns Magnetite.Certificates.SampleWasmV2MemCert
  cargo run --quiet -p magnetite-cli -- compile-aarch64-v2 gcd_plus_one \
    --dump-ir "$TMP_DIR/aarch64_ir/gcd_plus_one.mni2" \
    --out-bin "$TMP_DIR/gcd_plus_one.aarch64.v2.bin" \
    --out-manifest "$TMP_DIR/gcd_plus_one.aarch64.v2.manifest.json" \
    --emit-cert "$TMP_DIR/SampleAArch64V2Cert.lean" \
    --cert-ns Magnetite.Certificates.SampleAArch64V2Cert \
    --out-boot-img "$TMP_DIR/gcd_plus_one.aarch64.v2.boot.bin" \
    --out-boot-manifest "$TMP_DIR/gcd_plus_one.aarch64.v2.boot.manifest.json" \
    --emit-boot-cert "$TMP_DIR/SampleAArch64V2BootCert.lean" \
    --boot-cert-ns Magnetite.Certificates.SampleAArch64V2BootCert
  cargo run --quiet -p magnetite-cli -- compile-aarch64-v2 \
    --in-ir "$TMP_DIR/aarch64_ir/gcd_plus_one.mni2" \
    --out-bin "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.bin" \
    --out-manifest "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.manifest.json" \
    --emit-cert "$TMP_DIR/from_ir/SampleAArch64V2Cert.lean" \
    --cert-ns Magnetite.Certificates.SampleAArch64V2Cert \
    --out-boot-img "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.boot.bin" \
    --out-boot-manifest "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.boot.manifest.json" \
    --emit-boot-cert "$TMP_DIR/from_ir/SampleAArch64V2BootCert.lean" \
    --boot-cert-ns Magnetite.Certificates.SampleAArch64V2BootCert
  cargo run --quiet -p magnetite-cli -- compile-aarch64-v2 u64_mem_mix \
    --out-bin "$TMP_DIR/u64_mem_mix.aarch64.v2.bin" \
    --out-manifest "$TMP_DIR/u64_mem_mix.aarch64.v2.manifest.json" \
    --emit-cert "$TMP_DIR/SampleAArch64V2MemCert.lean" \
    --cert-ns Magnetite.Certificates.SampleAArch64V2MemCert
)

check_committed() {
  local generated="$1"
  local committed="$2"
  if [[ ! -f "$ROOT_DIR/$committed" ]]; then
    echo "ERROR: Committed file $committed is missing." >&2
    exit 1
  fi
  if ! cmp -s "$generated" "$ROOT_DIR/$committed"; then
    echo "ERROR: Generated output differs from committed $committed" >&2
    diff -u "$ROOT_DIR/$committed" "$generated" || true
    exit 1
  fi
  echo "    $committed matches CLI output byte-for-byte."
}

check_committed "$TMP_DIR/clamp_u32.wasm" "artifacts/clamp_u32.wasm"
check_committed "$TMP_DIR/clamp_u32.manifest.json" "artifacts/clamp_u32.manifest.json"
check_committed "$TMP_DIR/SampleCert.lean" "lean/Magnetite/Certificates/SampleCert.lean"
check_committed "$TMP_DIR/clamp_u32.rv32i.bin" "artifacts/clamp_u32.rv32i.bin"
check_committed "$TMP_DIR/clamp_u32.rv32i.elf" "artifacts/clamp_u32.rv32i.elf"
check_committed "$TMP_DIR/clamp_u32.rv32i.manifest.json" "artifacts/clamp_u32.rv32i.manifest.json"
check_committed "$TMP_DIR/SampleRv32iCert.lean" "lean/Magnetite/Certificates/SampleRv32iCert.lean"
check_committed "$TMP_DIR/gcd_plus_one.rv32i.v2.bin" "artifacts/gcd_plus_one.rv32i.v2.bin"
check_committed "$TMP_DIR/gcd_plus_one.rv32i.v2.elf" "artifacts/gcd_plus_one.rv32i.v2.elf"
check_committed "$TMP_DIR/gcd_plus_one.rv32i.v2.manifest.json" "artifacts/gcd_plus_one.rv32i.v2.manifest.json"
check_committed "$TMP_DIR/SampleRv32iV2Cert.lean" "lean/Magnetite/Certificates/SampleRv32iV2Cert.lean"
check_committed "$TMP_DIR/gcd_plus_one.rv32i.v2.boot.bin" "artifacts/gcd_plus_one.rv32i.v2.boot.bin"
check_committed "$TMP_DIR/gcd_plus_one.rv32i.v2.boot.manifest.json" "artifacts/gcd_plus_one.rv32i.v2.boot.manifest.json"
check_committed "$TMP_DIR/SampleRv32iV2BootCert.lean" "lean/Magnetite/Certificates/SampleRv32iV2BootCert.lean"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.bin" "artifacts/gcd_plus_one.rv32i.v2.bin"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.elf" "artifacts/gcd_plus_one.rv32i.v2.elf"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.manifest.json" "artifacts/gcd_plus_one.rv32i.v2.manifest.json"
check_committed "$TMP_DIR/from_ir/SampleRv32iV2Cert.lean" "lean/Magnetite/Certificates/SampleRv32iV2Cert.lean"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.boot.bin" "artifacts/gcd_plus_one.rv32i.v2.boot.bin"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.rv32i.v2.boot.manifest.json" "artifacts/gcd_plus_one.rv32i.v2.boot.manifest.json"
check_committed "$TMP_DIR/from_ir/SampleRv32iV2BootCert.lean" "lean/Magnetite/Certificates/SampleRv32iV2BootCert.lean"
check_committed "$TMP_DIR/u64_mem_mix.rv32i.v2.bin" "artifacts/u64_mem_mix.rv32i.v2.bin"
check_committed "$TMP_DIR/u64_mem_mix.rv32i.v2.elf" "artifacts/u64_mem_mix.rv32i.v2.elf"
check_committed "$TMP_DIR/u64_mem_mix.rv32i.v2.manifest.json" "artifacts/u64_mem_mix.rv32i.v2.manifest.json"
check_committed "$TMP_DIR/SampleRv32iV2MemCert.lean" "lean/Magnetite/Certificates/SampleRv32iV2MemCert.lean"
check_committed "$TMP_DIR/fib_rec.rv32i.v2.bin" "artifacts/fib_rec.rv32i.v2.bin"
check_committed "$TMP_DIR/fib_rec.rv32i.v2.elf" "artifacts/fib_rec.rv32i.v2.elf"
check_committed "$TMP_DIR/fib_rec.rv32i.v2.manifest.json" "artifacts/fib_rec.rv32i.v2.manifest.json"
check_committed "$TMP_DIR/SampleRv32iV2RecCert.lean" "lean/Magnetite/Certificates/SampleRv32iV2RecCert.lean"
check_committed "$TMP_DIR/gcd_plus_one.v2.wasm" "artifacts/gcd_plus_one.v2.wasm"
check_committed "$TMP_DIR/gcd_plus_one.v2.wasm.manifest.json" "artifacts/gcd_plus_one.v2.wasm.manifest.json"
check_committed "$TMP_DIR/SampleWasmV2Cert.lean" "lean/Magnetite/Certificates/SampleWasmV2Cert.lean"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.v2.wasm" "artifacts/gcd_plus_one.v2.wasm"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.v2.wasm.manifest.json" "artifacts/gcd_plus_one.v2.wasm.manifest.json"
check_committed "$TMP_DIR/from_ir/SampleWasmV2Cert.lean" "lean/Magnetite/Certificates/SampleWasmV2Cert.lean"
check_committed "$TMP_DIR/u64_mem_mix.v2.wasm" "artifacts/u64_mem_mix.v2.wasm"
check_committed "$TMP_DIR/u64_mem_mix.v2.wasm.manifest.json" "artifacts/u64_mem_mix.v2.wasm.manifest.json"
check_committed "$TMP_DIR/SampleWasmV2MemCert.lean" "lean/Magnetite/Certificates/SampleWasmV2MemCert.lean"
check_committed "$TMP_DIR/gcd_plus_one.aarch64.v2.bin" "artifacts/gcd_plus_one.aarch64.v2.bin"
check_committed "$TMP_DIR/gcd_plus_one.aarch64.v2.manifest.json" "artifacts/gcd_plus_one.aarch64.v2.manifest.json"
check_committed "$TMP_DIR/SampleAArch64V2Cert.lean" "lean/Magnetite/Certificates/SampleAArch64V2Cert.lean"
check_committed "$TMP_DIR/gcd_plus_one.aarch64.v2.boot.bin" "artifacts/gcd_plus_one.aarch64.v2.boot.bin"
check_committed "$TMP_DIR/gcd_plus_one.aarch64.v2.boot.manifest.json" "artifacts/gcd_plus_one.aarch64.v2.boot.manifest.json"
check_committed "$TMP_DIR/SampleAArch64V2BootCert.lean" "lean/Magnetite/Certificates/SampleAArch64V2BootCert.lean"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.bin" "artifacts/gcd_plus_one.aarch64.v2.bin"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.manifest.json" "artifacts/gcd_plus_one.aarch64.v2.manifest.json"
check_committed "$TMP_DIR/from_ir/SampleAArch64V2Cert.lean" "lean/Magnetite/Certificates/SampleAArch64V2Cert.lean"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.boot.bin" "artifacts/gcd_plus_one.aarch64.v2.boot.bin"
check_committed "$TMP_DIR/from_ir/gcd_plus_one.aarch64.v2.boot.manifest.json" "artifacts/gcd_plus_one.aarch64.v2.boot.manifest.json"
check_committed "$TMP_DIR/from_ir/SampleAArch64V2BootCert.lean" "lean/Magnetite/Certificates/SampleAArch64V2BootCert.lean"
check_committed "$TMP_DIR/u64_mem_mix.aarch64.v2.bin" "artifacts/u64_mem_mix.aarch64.v2.bin"
check_committed "$TMP_DIR/u64_mem_mix.aarch64.v2.manifest.json" "artifacts/u64_mem_mix.aarch64.v2.manifest.json"
check_committed "$TMP_DIR/SampleAArch64V2MemCert.lean" "lean/Magnetite/Certificates/SampleAArch64V2MemCert.lean"

echo ""
echo "==> Step 3/3: Running extraction drift check, Lean proofs, axiom audit, and lean4lean recheck..."
"$ROOT_DIR/scripts/verify-proofs.sh"

echo ""
echo "==> Verification pipeline passed."
