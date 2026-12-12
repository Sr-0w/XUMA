fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:xuma-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
