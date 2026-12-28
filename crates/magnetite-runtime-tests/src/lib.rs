//! Integration test crate executing identical Magnetite-emitted `.wasm` artifacts
//! on pinned NASA SpaceWasm (`v0.7.1`) and pinned `wasmi` (`2.0.5`), cross-checked
//! against strict WebAssembly Core 1.0 `wasmparser` validation and `magnetite-ir`.

pub mod random_ir;
