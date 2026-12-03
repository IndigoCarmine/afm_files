fn main() {
    // Embed the icon into the .exe so Explorer and the taskbar show it even
    // before the app creates a window. Only for the standalone app: a crate
    // that depends on the library (`default-features = false`) must not get
    // this resource linked into its own executable.
    #[cfg(windows)]
    if std::env::var_os("CARGO_FEATURE_APP").is_some() {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.compile().unwrap();
    }

    println!("cargo:rerun-if-changed=assets/icon.ico");
}
