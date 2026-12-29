# Contributing to busbar-plane-batch

Thanks for your interest in improving `busbar-plane-batch`.

## Project Layout

Every Busbar plugin repository follows the same twin-crate Cargo workspace layout:

- `plane-batch/`: plugin logic crate (`rlib`) holding `PLUGIN` and unit tests.
- `plane-batch-plugin/`: thin `cdylib` packaging crate exporting `busbar_plugin` behind `--features dropped-in`, plus ABI integration tests.
- `testing/conformance/`: `cases.toml`, `suites.tsv`, and pinned third-party conformance assets.

## Building and Testing

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo build --release --locked -p busbar-plane-batch-plugin --lib --features dropped-in
```

## License

Contributions are licensed under Apache-2.0. See [LICENSE](LICENSE).
