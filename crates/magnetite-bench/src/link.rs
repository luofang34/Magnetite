//! Loadable images: raw Magnetite `.text`, or relocatable objects linked by the pinned `rust-lld`.

use std::path::Path;
use std::process::Command;

use object::{Object, ObjectSection, ObjectSegment, ObjectSymbol};

use crate::{func_symbol, llvm_tool, Target};

/// Base load address of every image.
pub const CODE_BASE: u64 = 0x1000_0000;

#[derive(Clone, Debug)]
pub struct Segment {
    pub addr: u64,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct Image {
    pub target: Target,
    pub segments: Vec<Segment>,
    /// Entry address of `functions[i]`.
    pub entries: Vec<u64>,
    /// Size of the executable code, the code-size metric.
    pub text_bytes: u64,
    /// Load address and contents of the executable code, for disassembly.
    pub text_addr: u64,
    pub text: Vec<u8>,
}

impl Image {
    /// Wrap Magnetite's emitted `.text` bytes, which need no linking.
    pub fn from_text(target: Target, code_bytes: &[u8], entry_offsets: &[u64]) -> Image {
        Image {
            target,
            segments: vec![Segment {
                addr: CODE_BASE,
                data: code_bytes.to_vec(),
            }],
            entries: entry_offsets.iter().map(|o| CODE_BASE + o).collect(),
            text_bytes: code_bytes.len() as u64,
            text_addr: CODE_BASE,
            text: code_bytes.to_vec(),
        }
    }

    /// Statically link one relocatable object exporting `func_symbol(0..func_count)`.
    pub fn link(
        target: Target,
        obj_path: &Path,
        work_dir: &Path,
        func_count: usize,
    ) -> Result<Image, String> {
        Self::link_elf(target, obj_path, work_dir, func_count, &[])
    }

    /// Statically link what `func_symbol(0)` reaches in a `staticlib` rustc built from a
    /// `#![no_std]` crate. `text_bytes` leaves out the prebuilt `core`: a crate the Magnetite
    /// backend accepts reaches it only to format a panic message, which a `MiniIR v2` trap
    /// has no counterpart of.
    pub fn link_staticlib(
        target: Target,
        lib_path: &Path,
        work_dir: &Path,
    ) -> Result<Image, String> {
        let map_path = work_dir.join("image.map");
        let map_arg = format!("-Map={}", map_path.display());
        let mut image =
            Self::link_elf(target, lib_path, work_dir, 1, &["--gc-sections", &map_arg])?;
        let map = std::fs::read_to_string(&map_path).map_err(|e| e.to_string())?;
        // An input section's line: address, load address, size, alignment, `file:(section)`.
        image.text_bytes = map
            .lines()
            .filter_map(|line| {
                let fields: Vec<&str> = line.split_whitespace().collect();
                let from = *fields.get(4)?;
                let is_code = from.contains(":(.text") && !from.contains("(core-");
                is_code.then(|| u64::from_str_radix(fields[2], 16).ok())?
            })
            .sum();
        Ok(image)
    }

    fn link_elf(
        target: Target,
        input: &Path,
        work_dir: &Path,
        func_count: usize,
        extra_args: &[&str],
    ) -> Result<Image, String> {
        let exe = work_dir.join("image.elf");
        let out = Command::new(llvm_tool("rust-lld"))
            .args(["-flavor", "gnu", "-static", "--no-rosegment", "-e"])
            .arg(func_symbol(0))
            .arg(format!("--image-base=0x{CODE_BASE:x}"))
            .args(extra_args)
            .arg("-o")
            .arg(&exe)
            .arg(input)
            .output()
            .map_err(|e| format!("rust-lld: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "rust-lld failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let bytes = std::fs::read(&exe).map_err(|e| e.to_string())?;
        let file = object::File::parse(&*bytes).map_err(|e| e.to_string())?;

        let mut segments = Vec::new();
        for seg in file.segments() {
            let mut data = seg.data().map_err(|e| e.to_string())?.to_vec();
            data.resize(seg.size() as usize, 0);
            if !data.is_empty() {
                segments.push(Segment {
                    addr: seg.address(),
                    data,
                });
            }
        }
        let mut entries = Vec::with_capacity(func_count);
        for fi in 0..func_count {
            let name = func_symbol(fi);
            let sym = file
                .symbols()
                .find(|s| s.name() == Ok(name.as_str()))
                .ok_or_else(|| format!("symbol {name} missing from linked image"))?;
            entries.push(sym.address());
        }
        let text = file
            .section_by_name(".text")
            .ok_or("linked image has no .text")?;
        Ok(Image {
            target,
            segments,
            entries,
            text_bytes: text.size(),
            text_addr: text.address(),
            text: text.data().map_err(|e| e.to_string())?.to_vec(),
        })
    }
}
