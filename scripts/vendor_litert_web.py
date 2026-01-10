#!/usr/bin/env python3
import argparse
import io
import os
import tarfile
import urllib.request


def fetch_tarball(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def extract_files(tar_bytes, mappings, output_dir):
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for src, dest in mappings.items():
            member = tar.getmember(src)
            out_path = os.path.join(output_dir, dest)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with tar.extractfile(member) as handle, open(out_path, "wb") as out:
                out.write(handle.read())


def extract_prefix(tar_bytes, prefix, output_dir):
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.name.startswith(prefix) or member.isdir():
                continue
            rel = member.name[len(prefix) :]
            out_path = os.path.join(output_dir, rel)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with tar.extractfile(member) as handle, open(out_path, "wb") as out:
                out.write(handle.read())


def main():
    parser = argparse.ArgumentParser(description="Vendor LiteRT Web runtime locally.")
    parser.add_argument("--output-dir", default="html/vendor")
    parser.add_argument("--litert-version", default="2.0.0")
    args = parser.parse_args()

    litert_url = (
        f"https://registry.npmjs.org/@litertjs/core/-/core-{args.litert_version}.tgz"
    )
    wasm_utils_url = (
        f"https://registry.npmjs.org/@litertjs/wasm-utils/-/wasm-utils-{args.litert_version}.tgz"
    )
    litert_tar = fetch_tarball(litert_url)
    wasm_utils_tar = fetch_tarball(wasm_utils_url)

    extract_files(
        litert_tar,
        {"package/dist/index.js": "litertjs/core/index.js"},
        args.output_dir,
    )

    extract_prefix(
        litert_tar,
        "package/wasm/",
        os.path.join(args.output_dir, "litertjs", "core", "wasm"),
    )

    extract_files(
        wasm_utils_tar,
        {"package/dist/index.js": "litertjs/wasm-utils/index.js"},
        args.output_dir,
    )

    print(f"vendored runtime to {args.output_dir}")


if __name__ == "__main__":
    main()
