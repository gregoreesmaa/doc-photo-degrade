#![cfg(feature = "cli")]

use doc_photo_degrade::DegradeParams;
use image::{Rgb, RgbImage};
use std::process::Command;

fn synthetic_page(w: u32, h: u32) -> RgbImage {
    let mut img = RgbImage::from_pixel(w, h, Rgb([250, 248, 244]));
    for y in (h / 4..h * 3 / 4).step_by(8) {
        for x in w / 6..w * 5 / 6 {
            img.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    img
}

#[test]
fn cli_single_file_smoke_and_dir_order_independence() {
    let base = std::env::temp_dir().join(format!("doc-photo-degrade-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let in_dir_a = base.join("in_a");
    let in_dir_b = base.join("in_b");
    let out_single = base.join("out_single");
    let out_a = base.join("out_a");
    let out_b = base.join("out_b");
    std::fs::create_dir_all(&in_dir_a).unwrap();
    std::fs::create_dir_all(&in_dir_b).unwrap();

    let img = synthetic_page(96, 96);
    let single_path = base.join("page.png");
    img.save(&single_path).unwrap();

    // 1. Single-file CLI smoke test
    let status = Command::new(env!("CARGO_BIN_EXE_doc-photo-degrade"))
        .args([
            "--cpu",
            "--input",
            single_path.to_str().unwrap(),
            "--out-dir",
            out_single.to_str().unwrap(),
            "--seed",
            "42",
            "--scale-min",
            "1.0",
        ])
        .status()
        .expect("run doc-photo-degrade CLI");
    assert!(status.success(), "CLI exited with {status}");

    let out_img = out_single.join("page_degraded.png");
    let out_json = out_single.join("page_degraded_params.json");
    assert!(out_img.is_file(), "missing output image");
    assert!(out_json.is_file(), "missing output params JSON");

    let params: DegradeParams =
        serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(params.schema_version, 1);
    assert_eq!(params.file_seed, 42);
    assert_eq!(params.backend, "cpu");

    // 2. Directory seeding is order-independent (adding another file does not change target's seed)
    img.save(in_dir_a.join("target.png")).unwrap();
    img.save(in_dir_b.join("aaa_extra.png")).unwrap();
    img.save(in_dir_b.join("target.png")).unwrap();

    for (in_d, out_d) in [(&in_dir_a, &out_a), (&in_dir_b, &out_b)] {
        let st = Command::new(env!("CARGO_BIN_EXE_doc-photo-degrade"))
            .args([
                "--cpu",
                "--input",
                in_d.to_str().unwrap(),
                "--out-dir",
                out_d.to_str().unwrap(),
                "--seed",
                "99",
                "--scale-min",
                "1.0",
            ])
            .status()
            .expect("run doc-photo-degrade dir CLI");
        assert!(st.success());
    }

    let pa: DegradeParams = serde_json::from_str(
        &std::fs::read_to_string(out_a.join("target_degraded_params.json")).unwrap(),
    )
    .unwrap();
    let pb: DegradeParams = serde_json::from_str(
        &std::fs::read_to_string(out_b.join("target_degraded_params.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        pa.file_seed, pb.file_seed,
        "directory file seed must depend only on (master_seed, filename)"
    );
    assert_eq!(
        std::fs::read(out_a.join("target_degraded.png")).unwrap(),
        std::fs::read(out_b.join("target_degraded.png")).unwrap(),
        "directory output bytes for target.png must be bit-identical regardless of sibling files"
    );

    let _ = std::fs::remove_dir_all(&base);
}
