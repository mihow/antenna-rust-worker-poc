//! Build script: links the clang runtime on macOS so the bundled ONNX Runtime links.
//!
//! ONNX Runtime's CoreML code calls `__isPlatformVersionAtLeast` (from Objective-C
//! `@available` checks). That symbol lives in clang's runtime library, which rustc does not
//! link because it passes `-nodefaultlibs`. With recent Xcode toolchains the link then
//! fails with "Undefined symbols ... ___isPlatformVersionAtLeast", in CPU builds too,
//! because ort's macOS ONNX Runtime always contains the CoreML provider.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let output = std::process::Command::new("xcrun")
        .args(["clang", "--print-runtime-dir"])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
        // Without Xcode command-line tools there is no clang runtime to find; the link
        // error that follows names the missing symbol, so say why here.
        _ => println!(
            "cargo:warning=could not find the clang runtime with `xcrun clang --print-runtime-dir`"
        ),
    }
}
