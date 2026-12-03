use cudaforge::{KernelBuilder, Result};
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/compatibility.cuh");
    println!("cargo::rerun-if-changed=src/cuda_utils.cuh");
    println!("cargo::rerun-if-changed=src/binary_op_macros.cuh");

    // Build for PTX
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("ptx.rs");
    let bindings = KernelBuilder::new()
        .source_dir("src") // Scan src/ for .cu files
        .exclude(&["moe_*.cu"]) // Exclude moe kernels for ptx build
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3")
        .build_ptx()?;

    bindings.write(&ptx_path)?;

    let mut moe_builder = KernelBuilder::default()
        .source_files(vec![
            "src/moe/moe_gguf.cu",
            "src/moe/moe_wmma.cu",
            "src/moe/moe_wmma_gguf.cu",
        ])
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3");

    // Disable bf16 WMMA kernels on GPUs older than sm_80 (Ampere).
    // bf16 WMMA fragments require compute capability >= 8.0.
    let compute_cap = cudaforge::detect_compute_cap()
        .map(|arch| arch.base())
        .unwrap_or(80);
    if compute_cap < 80 {
        moe_builder = moe_builder.arg("-DNO_BF16_KERNEL");
    }

    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            moe_builder = moe_builder.arg("-D_USE_MATH_DEFINES");
        }
    }

    if !is_target_msvc {
        moe_builder = moe_builder.arg("-Xcompiler").arg("-fPIC");
    }

    moe_builder.build_lib(out_dir.join("libmoe.a"))?;
    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    // The MoE kernels' CUDA runtime, linked statically: cudarc loads the
    // CUDA libraries at run time (dynamic-loading), and the static runtime
    // loads the driver library itself on first use, so the binary asks for
    // no CUDA library when it starts and runs without the NVIDIA driver.
    for dir in cuda_lib_dirs() {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !is_target_msvc {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=pthread");
    }
    Ok(())
}

/// The CUDA toolkit's library directories: from CUDA_PATH, CUDA_ROOT,
/// CUDA_HOME or CUDA_TOOLKIT_ROOT_DIR, else nvcc's toolkit, else
/// /usr/local/cuda.
fn cuda_lib_dirs() -> Vec<PathBuf> {
    let vars = [
        "CUDA_PATH",
        "CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_TOOLKIT_ROOT_DIR",
    ];
    for var in vars {
        println!("cargo::rerun-if-env-changed={var}");
    }
    let mut roots: Vec<PathBuf> = vars
        .iter()
        .filter_map(|var| env::var_os(var).map(PathBuf::from))
        .collect();
    if let Some(nvcc) = env::var_os("PATH").and_then(|path| {
        env::split_paths(&path)
            .map(|dir| dir.join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" }))
            .find(|nvcc| nvcc.is_file())
    }) {
        if let Some(root) = nvcc.parent().and_then(|bin| bin.parent()) {
            roots.push(root.to_path_buf());
        }
    }
    roots.push(PathBuf::from("/usr/local/cuda"));
    roots
        .iter()
        .flat_map(|root| {
            ["lib64", "lib", "lib/x64", "targets/x86_64-linux/lib"].map(|lib| root.join(lib))
        })
        .filter(|dir| dir.is_dir())
        .collect()
}
