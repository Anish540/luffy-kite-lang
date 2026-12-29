use std::fs;
use std::path::PathBuf;

fn script(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join(name);
    fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

#[test]
fn install_scripts_download_release_assets_without_running_them() {
    let sh = script("install.sh");
    let ps = script("install.ps1");

    for (name, text, marker) in [
        ("install.sh", &sh, "RELEASE_URL="),
        ("install.ps1", &ps, "$ReleaseUrl ="),
    ] {
        assert!(
            text.lines().take(5).any(|line| line.contains(marker)),
            "{name} should define its release URL near the top"
        );
        assert!(
            text.contains("https://github.com/Anish540/luffy-kite-lang/releases/latest/download"),
            "{name} should point at the GitHub release downloads"
        );
        assert!(
            text.contains("LUFFY_RELEASE_URL"),
            "{name} should allow overriding the release URL"
        );
    }

    assert!(sh.contains("luffy-x86_64-unknown-linux-gnu.tar.gz"));
    assert!(sh.contains("tar -xzf"));
    assert!(sh.contains("install -m 0755"));
    for forbidden in ["./luffy", "chmod +x", "eval "] {
        assert!(
            !sh.contains(forbidden),
            "install.sh should extract and copy, not execute the download ({forbidden})"
        );
    }

    assert!(ps.contains("luffy-x86_64-pc-windows-msvc.zip"));
    assert!(ps.contains("Expand-Archive"));
    assert!(ps.contains("Copy-Item"));
    for forbidden in [
        "Start-Process",
        "Invoke-Expression",
        "& $Binary",
        "& $Destination",
    ] {
        assert!(
            !ps.contains(forbidden),
            "install.ps1 should extract and copy, not execute the download ({forbidden})"
        );
    }
}
