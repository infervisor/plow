{
  description = "plow — inference compiler/runtime (Rust workspace)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAll = nixpkgs.lib.genAttrs systems;

      # ONE source for the version. It used to be the string "0.1.0" written out
      # in five derivations, independent of `[workspace.package]`, so the flake
      # and cargo could disagree about what they had just built.
      cargoVersion =
        (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.version;
      # A release is `<semver>+<commit>`: the semver says what changed, the commit
      # says exactly which source produced the bytes. `self.shortRev` exists only
      # for a clean tree, which is the point — an artifact built from a dirty
      # checkout must not claim a commit it does not correspond to.
      gitShort = self.shortRev or self.dirtyShortRev or "unknown";
      releaseVersion = "${cargoVersion}+${gitShort}";
      # allowUnfree is for the CUDA toolchain only (nvcc's EULA); ROCm is free.
      # The insecure-package allowance is exactly the optional vllm baseline
      # shell (nixpkgs flags this release; it never enters a plow build).
      pkgsFor = system:
        let
          pkgsBase = import nixpkgs {
            inherit system;
            overlays = [ (import rust-overlay) ];
            config = {
              allowUnfree = true;
              permittedInsecurePackages = [ "python3.13-vllm-0.27.0" ];
            };
          };
          rustPkg = pkgsBase.rust-bin.stable."1.101.0".default.override {
            extensions = [ "rust-src" "rustfmt" "clippy" ];
          };
          rustPlatform = pkgsBase.makeRustPlatform {
            cargo = rustPkg;
            rustc = rustPkg;
          };
        in
        pkgsBase // {
          inherit rustPlatform;
          rustc = rustPkg;
          cargo = rustPkg;
          rustfmt = rustPkg;
          clippy = rustPkg;
        };

      cargoLock = {
        lockFile = ./Cargo.lock;
        # tools/bench's optional `ib` feature pins a git dependency; importCargoLock
        # needs its hash spelled out even though plowc/plowrt never compile it.
        outputHashes = {
          "inference-benchmarker-1.1.0" = "sha256-Tr/urmjuYQXH50kxCn05DOLfv4JTYv+mjsBv5EhQXAE=";
          # `plowrt push`'s bucket client (crates/plowrt/Cargo.toml).
          "object_store-0.14.2" = "sha256-mT3o58v/2cYCx7LEQ5QiP1pOP/TLxZ+cpNLEiVXA5dw=";
        };
      };

      # GPU toolchains, from nix. This is what makes the build self-contained:
      # no /opt/rocm, no /usr/local/cuda anywhere in a `nix build`.
      #
      # VERSION NOTE: ROCm here is 7.14.1 (clang-23), the latest stable relocatable
      # TheRock SDK (2026-08-31); kernel measurements before 2026-09-24 were taken on 7.14.0. The gfx94X
      # family package carries the MI300/MI325 kernel packs. Its compiler,
      # device-lib bitcode and ROCr can also compile Plow gfx950 code objects;
      # only vendor math-library kernel packs are family-specific, and Plow
      # links none of those into its interpreter.
      rocmVersion = "7.14.1";
      gpuToolsFor = pkgs: rec {
        cuda = pkgs.cudaPackages;
        rocm = pkgs.stdenv.mkDerivation {
          pname = "rocm-therock-gfx94X-dcgpu";
          version = rocmVersion;
          src = pkgs.fetchurl {
            url = "https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-gfx94X-dcgpu-${rocmVersion}.tar.gz";
            sha256 = "1h4jp3kl78j6m8rixb5a9r0bd8q6wqsaw5ywh2r71w5a1mrzjdnz";
          };
          dontUnpack = true;
          # autoPatchelf sets the nix ELF interpreter and resolves the few
          # NEEDED libs the SDK does not bundle; everything else already
          # carries $ORIGIN rpaths. IgnoreMissing: the tree ships hundreds of
          # test/bench binaries whose extra deps plow never runs.
          nativeBuildInputs = [ pkgs.autoPatchelfHook ];
          buildInputs = [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
            pkgs.zstd
            pkgs.ncurses
            pkgs.libxml2
            pkgs.libdrm
            pkgs.numactl
            pkgs.elfutils
            pkgs.expat
          ];
          autoPatchelfIgnoreMissingDeps = true;
          dontStrip = true;
          installPhase = ''
            runHook preInstall
            mkdir -p $out
            tar -xzf $src -C $out --strip-components=1

            # AMD's clang expects a host gcc under /usr for libstdc++ and libc
            # headers; the nix sandbox has no /usr, and the HIP runtime wrapper
            # includes <cstdlib> in every device pass. Clang loads
            # <basename>.cfg from the invoked binary's directory (symlink dir
            # counts), so baking the paths here makes hipcc/clang work for any
            # caller with no environment setup — and pins ONE glibc, the same
            # one everything else in the flake uses.
            gccdir=$(echo ${pkgs.gcc-unwrapped}/lib/gcc/*/*)
            for dir in $out/bin $out/lib/llvm/bin; do
              for c in clang clang++ clang-23 clang-cpp amdclang amdclang++ amdclang-cpp; do
                [ -e "$dir/$c" ] || continue
                # -idirafter, NOT -isystem: libstdc++'s <cmath> reaches libc via
                # #include_next, which only searches directories AFTER the C++
                # headers — an -isystem libc lands before them and math.h is
                # "not found" the moment no /usr/include is there to mask it.
                printf -- '--gcc-install-dir=%s\n-idirafter %s\n' \
                  "$gccdir" "${pkgs.glibc.dev}/include" > "$dir/$c.cfg"
              done
            done
            runHook postInstall
          '';
          meta = {
            description = "ROCm ${rocmVersion} SDK (TheRock stable, clang-23)";
            platforms = [ "x86_64-linux" ];
          };
        };
        # ROCm 10.0 (clang-23, newer LLVM than 7.14.1) for gfx950 codegen A/Bs, via
        # `nix develop .#rocm10`. AMD ships 10.0 only as apt packages (no TheRock
        # tarball), and this pin is the PRERELEASE 10.0.0~pre4 from the 26.14 repo.
        # Compile-only: the shell keeps the 7.14.1 runtime libraries.
        rocm10Version = "10.0.0-pre4";
        rocm10 = pkgs.stdenv.mkDerivation {
          pname = "rocm-gfx950-apt";
          version = rocm10Version;
          srcs = map
            ({ name, sha256 }: pkgs.fetchurl {
              url = "https://repo.radeon.com/rocmradeon/apt/26.14/pool/main/a/${name}/${name}_10.0.0%7epre4-32424980240_amd64.deb";
              inherit sha256;
            })
            [
              { name = "amdrocm-base10.0"; sha256 = "23ce8b26903db45ef47b12e69c37314ad24fe3eb1f9b3f58765232467f7257a5"; }
              { name = "amdrocm-llvm10.0"; sha256 = "e8ca0035f271518d606977e1d3cb3397b455b0729746bf43671053c14345195f"; }
              { name = "amdrocm-runtime10.0"; sha256 = "19f01bf23f0b89d97c296c02753b4666fec466118153997a31e00130ddb1c0f3"; }
              { name = "amdrocm-runtime-dev10.0"; sha256 = "7a382a0b5da927341758603e4700cecb4f3dc0edf069a0078516ab005a18677e"; }
              { name = "amdrocm-sysdeps10.0"; sha256 = "ad9623365b125cbc69978e482edfa4c95215dff928e6e319c852a53d61348c79"; }
            ];
          dontUnpack = true;
          nativeBuildInputs = [ pkgs.autoPatchelfHook pkgs.dpkg ];
          buildInputs = rocm.buildInputs;
          autoPatchelfIgnoreMissingDeps = true;
          dontStrip = true;
          installPhase = ''
            runHook preInstall
            mkdir -p root $out
            for d in $srcs; do dpkg-deb -x "$d" root; done
            cp -a root/opt/rocm/core-10.0/. $out/
            gccdir=$(echo ${pkgs.gcc-unwrapped}/lib/gcc/*/*)
            for dir in $out/bin $out/lib/llvm/bin; do
              for c in clang clang++ clang-23 clang-cpp amdclang amdclang++ amdclang-cpp; do
                [ -e "$dir/$c" ] || continue
                printf -- '--gcc-install-dir=%s\n-idirafter %s\n' \
                  "$gccdir" "${pkgs.glibc.dev}/include" > "$dir/$c.cfg"
              done
            done
            runHook postInstall
          '';
          meta = {
            description = "ROCm ${rocm10Version} gfx950 compiler (apt prerelease, clang-23)";
            platforms = [ "x86_64-linux" ];
          };
        };
        rocm10LlvmBin = "${rocm10}/lib/llvm/bin";
        hip10DeviceLibPath = "${rocm10}/lib/llvm/amdgcn/bitcode";
        # Classic /opt/rocm layout: bundler and llvm-readelf share lib/llvm/bin
        # (hipcc_hsaco.sh finds readelf next to the bundler via dirname).
        rocmLlvmBin = "${rocm}/lib/llvm/bin";
        # Explicit for the same reason as ever: a clang that cannot find the
        # bitcode dies with "cannot find ROCm device library" on --genco.
        hipDeviceLibPath = "${rocm}/lib/llvm/amdgcn/bitcode";
        # Classic single-prefix layout: bin/nvcc, bin/cuobjdump, include/ — the
        # shape the scripts' `$(dirname $NVCC)` discovery expects.
        cudatoolkit = cuda.cudatoolkit;
        # The PATH the scripts' `env -i` nvcc calls run under (PLOW_NVCC_PATH in
        # runtime/cmake/nvcc_cubin.sh and scripts/build_sm90a_cubin.sh): the nix
        # sandbox has no /usr/bin, so nvcc's host compiler must come from here.
        nvccPath = pkgs.lib.makeBinPath [
          cudatoolkit
          cuda.backendStdenv.cc
          pkgs.coreutils
          pkgs.gnugrep
          pkgs.gnused
          pkgs.bash
        ];
        # -ccbin: nix's nvcc has no default host compiler. -I: nvcc resolves its
        # TOP through the bin/nvcc symlink to the real cuda_nvcc package, whose
        # include/ lacks cuda_runtime.h — the merged toolkit's include has it.
        nvccCcbin = "-ccbin ${cuda.backendStdenv.cc}/bin -I ${cudatoolkit}/include";
      };
    in
    {
      packages = forAll (system:
        let
          pkgs = pkgsFor system;
          lib = pkgs.lib;
          isLinux = pkgs.stdenv.isLinux;
          isDarwin = pkgs.stdenv.isDarwin;
          # The GPU toolchains only exist here: the ROCm SDK tarball is a
          # linux-x86_64 binary distribution.
          isGpuHost = system == "x86_64-linux";
          src = ./.;
          gpu = gpuToolsFor pkgs;

          # The platform triple a release is keyed by, and the one a client
          # matches itself against in `v1/plow-runtime/index.json`.
          releaseTriple =
            {
              "x86_64-linux" = "x86_64-unknown-linux-gnu";
              "aarch64-linux" = "aarch64-unknown-linux-gnu";
              "aarch64-darwin" = "aarch64-apple-darwin";
              "x86_64-darwin" = "x86_64-apple-darwin";
            }
            .${system};

          # A release asset: the binary, a tarball, and the digest a client
          # verifies before it runs anything.
          #
          # The digest is computed here rather than by the publisher so it is a
          # property of the BUILD, not of whatever later handled the bytes.
          mkRelease =
            { features
            , target ? null
            , rustPlatform ? pkgs.rustPlatform
            , suffix ? ""
            }:
            let
              triple = if target != null then target else releaseTriple;
              bin = rustPlatform.buildRustPackage {
                pname = "plowrt";
                version = cargoVersion;
                inherit src cargoLock;
                buildFeatures = features;
                cargoBuildFlags = [ "--package" "plowrt" ];
                env.PCRE2_SYS_STATIC = "1";
                # What `plowrt --version` prints: the published version, commit
                # included, not the bare semver.
                env.PLOW_RELEASE_VERSION = releaseVersion;
                # The release build is the artifact; its tests run in CI on the
                # feature set that owns them, not again per triple.
                doCheck = false;
              };
              # The compiler ships in the same tarball, built from the same
              # commit for the same triple. `install.sh` installs `plowrt` only.
              compiler = rustPlatform.buildRustPackage {
                pname = "plowc";
                version = cargoVersion;
                inherit src cargoLock;
                cargoBuildFlags = [ "--package" "plowc" "--bin" "plowc" ];
                doCheck = false;
              };
              name = "plowrt-${releaseVersion}-${triple}${suffix}";
            # A dynamic Linux release is re-pointed at the host's loader and
            # loses its nix rpath: as built, the ELF interpreter is a
            # /nix/store glibc that exists on no serving host (v0.1.1 shipped
            # that way and ran nowhere). The digest below is of the patched
            # bytes, which are the bytes the registry serves. Needs glibc
            # >= 2.38 on the host; the static (musl) release needs nothing.
            interp =
              {
                "x86_64-unknown-linux-gnu" = "/lib64/ld-linux-x86-64.so.2";
                "aarch64-unknown-linux-gnu" = "/lib/ld-linux-aarch64.so.1";
              }
              .${triple} or null;
          in
            pkgs.runCommand name { nativeBuildInputs = [ pkgs.gnutar pkgs.gzip pkgs.coreutils ] ++ lib.optional (interp != null) pkgs.patchelf; } ''
              mkdir -p $out "$TMPDIR/${name}"
              cp ${bin}/bin/plowrt ${compiler}/bin/plowc "$TMPDIR/${name}/"
              chmod u+w "$TMPDIR/${name}"/*
              ${lib.optionalString (interp != null) ''
                patchelf --set-interpreter ${interp} --remove-rpath "$TMPDIR/${name}/plowrt" "$TMPDIR/${name}/plowc"
              ''}
              # Deterministic: a fixed mtime, sorted entries, owner stripped, and
              # no gzip timestamp, so rebuilding the same commit reproduces the
              # same digest and the store dedups it.
              tar --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner \
                  -C "$TMPDIR" -cf - "${name}" | gzip -n -9 > "$out/${name}.tar.gz"
              ( cd $out && sha256sum "${name}.tar.gz" > "${name}.tar.gz.sha256" )
              cat > $out/release.json <<EOF
              {
                "version": "${releaseVersion}",
                "semver": "${cargoVersion}",
                "commit": "${gitShort}",
                "triple": "${triple}",
                "features": [${lib.concatMapStringsSep ", " (f: ''"${f}"'') features}],
                "file": "${name}.tar.gz"
              }
              EOF
            '';

          # One cmake configure per served-object family, driving the canonical
          # tables in runtime/CMakeLists.txt (never the per-object scripts: the
          # tables are the single definition of each object's define set, and
          # this file must not become another copy that drifts).
          mkHsaco = arch: extraFlags: pkgs.stdenv.mkDerivation {
            pname = "plow-interp-${arch}";
            version = cargoVersion;
            src = ./runtime;
            nativeBuildInputs = [ pkgs.cmake ];
            cmakeFlags = [
              "-DPLOW_GFX950_HSACO=ON"
              "-DPLOW_HSACO_ARCH=${arch}"
              "-DPLOW_HSACO_HIPCC=${gpu.rocm}/bin/hipcc"
              "-DPLOW_HSACO_BUNDLER=${gpu.rocmLlvmBin}/clang-offload-bundler"
              "-DPLOW_HSACO_DIR=${placeholder "out"}/hsaco/${arch}"
            ] ++ extraFlags;
            env.HIP_DEVICE_LIB_PATH = gpu.hipDeviceLibPath;
            buildPhase = ''
              runHook preBuild
              cmake --build . --target gfx950_hsaco -j "$NIX_BUILD_CORES"
              runHook postBuild
            '';
            dontInstall = true;
            meta = {
              description = "plow ${arch} persistent-interpreter code objects (.elf hsaco)";
              platforms = lib.platforms.linux;
            };
          };

          mkNvCubin = tag: flags: pkgs.stdenv.mkDerivation {
            pname = "plow-interp-${tag}";
            version = cargoVersion;
            src = ./runtime;
            nativeBuildInputs = [ pkgs.cmake ];
            cmakeFlags = [
              "-DPLOW_CUBIN_NVCC=${gpu.cudatoolkit}/bin/nvcc"
              "-DPLOW_CUBIN_DIR=${placeholder "out"}/cubin"
            ] ++ flags;
            env = {
              PLOW_NVCC_PATH = gpu.nvccPath;
              NVCC_PREPEND_FLAGS = gpu.nvccCcbin;
            };
            buildPhase = ''
              runHook preBuild
              cmake --build . --target nv_cubins -j "$NIX_BUILD_CORES"
              runHook postBuild
            '';
            dontInstall = true;
            meta = {
              description = "plow ${tag} interpreter cubins `plowrt serve` loads";
              platforms = lib.platforms.linux;
            };
          };
        in
        rec {
          default = plowrt;

          # --- version bump ---------------------------------------------------
          #   nix run .#bump            0.1.1 -> 0.1.2
          #   nix run .#bump -- 1.0.0   exactly 1.0.0
          # Run from the repo root: workspace version in Cargo.toml, the
          # workspace crates' Cargo.lock entries.
          bump = pkgs.writeShellApplication {
            name = "plow-bump";
            runtimeInputs = [ pkgs.coreutils pkgs.gnused pkgs.gawk pkgs.gnugrep ];
            text = ''
              die() { echo "bump: $*" >&2; exit 1; }

              [ -f Cargo.lock ] && [ -f Cargo.toml ] || die "run this from the plow repo root"
              [ "$#" -le 1 ] || die "usage: nix run .#bump [-- X.Y.Z]"

              semver() { [[ "$1" =~ ^(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})$ ]]; }

              current="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"$/\1/p' Cargo.toml)"
              semver "$current" || die "Cargo.toml workspace version is not X.Y.Z (found '$current')"

              IFS=. read -r major minor patch <<<"$current"
              if [ "$#" -eq 0 ]; then
                next="$major.$minor.$((patch + 1))"
              else
                next="$1"
                semver "$next" || die "'$next' is not MAJOR.MINOR.PATCH"
              fi

              names=()
              for m in $(sed -n '/^members/,/^]/p' Cargo.toml | grep -o '"[^"]*"' | tr -d '"'); do
                names+=("$(sed -n 's/^name = "\(.*\)"$/\1/p' "$m/Cargo.toml" | head -n1)")
              done

              sed -i "0,/^version = \"$current\"$/s//version = \"$next\"/" Cargo.toml
              awk -v names=" ''${names[*]} " -v from="$current" -v to="$next" '
                /^name = "/ { n = $3; gsub(/"/, "", n); pending = index(names, " " n " ") > 0 }
                pending && $0 == "version = \"" from "\"" { $0 = "version = \"" to "\""; pending = 0 }
                { print }
              ' Cargo.lock > Cargo.lock.new && mv Cargo.lock.new Cargo.lock

              echo "plow $current -> $next"
            '';
          };

          # --- compiler -------------------------------------------------------
          # Pure Rust, thanks to the rustls TLS stack (the workspace pins hf-hub
          # with `default-features = false`, so no native-tls → no openssl-sys).
          # Nothing here needs pkg-config or a system library. Builds on darwin
          # too: macOS is a supported plowc host.
          plowc = pkgs.rustPlatform.buildRustPackage {
            pname = "plowc";
            version = cargoVersion;
            inherit src cargoLock;

            cargoBuildFlags = [ "--package" "plowc" ];
            cargoTestFlags = [ "--package" "plowc" ];

            meta = {
              description = "plow compiler: model/network → packet streams for a hardware spec";
              mainProgram = "plowc";
              platforms = nixpkgs.lib.platforms.unix;
            };
          };

          # --- runtime (one binary, CPU + GPU) ---------------------------------
          # On Linux: a single artifact that serves CPU and GPU. Both vendor
          # backends are compiled in, but neither is *linked*: `device::select`
          # `dlopen`s libcuda.so.1 / libamdhip64.so at startup and falls back to
          # the CPU reference backend when neither loads. So this builds on a
          # machine with no GPU toolchain, runs on a machine with no GPU driver,
          # and lights up the GPU when one is present — and one process can drive
          # NVIDIA and AMD side by side (`cu*` and `hip*` share no symbol names).
          #
          # It is therefore *dynamically* linked, and cannot be `crt-static`: a
          # static musl binary cannot `dlopen` at all (musl stubs it out), which
          # would make the GPU path dead code on every host. What it links is only
          # libc/libm/libdl/libgcc_s — every Rust crate is still static, and there
          # is no GPU link-time dependency. Speed comes from the release profile
          # (fat LTO, one codegen unit, panic=abort) — see the workspace Cargo.toml.
          #
          # On darwin: CPU reference backend only. There is no CUDA or ROCm on
          # macOS, so the GPU features stay off and the binary serves the CPU path.
          plowrt = pkgs.rustPlatform.buildRustPackage {
            pname = "plowrt";
            version = cargoVersion;
            inherit src cargoLock;

            # `hsa`, not "rocm": the AMD backend is direct ROCr (dlopen of
            # libhsa-runtime64), no HIP runtime involved.
            buildFeatures = lib.optionals isLinux [ "cuda" "hsa" ];
            cargoBuildFlags = [ "--package" "plowrt" ];
            # Every test binary runs: a failure in one does not hide the rest.
            cargoTestFlags = [ "--package" "plowrt" "--no-fail-fast" ];
            # The check phase compiles some 50 test binaries, and on the release
            # profile (fat LTO, one codegen unit) each is a whole-program LTO
            # link: 58 of this package's 70 minutes in CI. The tests still build
            # optimized (opt-level 3, no debug assertions); only link-time
            # optimization is dropped for them. The installed binaries were
            # copied aside after the build phase (cargoInstallPostBuildHook), so
            # they keep fat LTO.
            preCheck = ''
              export CARGO_PROFILE_RELEASE_LTO=off
              export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
            '';

            meta = {
              description = "plow host runtime — CPU + GPU in one binary on Linux (drivers dlopen'd), CPU-only on darwin";
              mainProgram = "plowrt";
              platforms = nixpkgs.lib.platforms.unix;
            };
          };
        }
        // lib.optionalAttrs isLinux {
          # --- C runtime core (CPU) --------------------------------------------
          # libplow_runtime.a: packet decode, dispatch table, interpreter, memmap,
          # and the CPU golden kernels that serve as the correctness oracle. Built
          # PIC so the GPU plugins can absorb it. Runs the ctest suite on build.
          plow-runtime = pkgs.stdenv.mkDerivation {
            pname = "plow-runtime";
            version = cargoVersion;
            # The whole tree, not ./runtime: the C core includes ../include/packet.h
            # (the ABI header the Rust side shares), which a runtime-only src cuts off.
            inherit src;
            preConfigure = "cd runtime";

            nativeBuildInputs = [ pkgs.cmake ];
            doCheck = true;
            checkPhase = ''
              runHook preCheck
              ctest --output-on-failure
              runHook postCheck
            '';

            meta = {
              description = "plow C runtime core + CPU golden kernels";
              platforms = nixpkgs.lib.platforms.linux;
            };
          };
        }
        // lib.optionalAttrs isGpuHost (rec {
          # --- served interpreter objects, one package per arch -----------------
          # ROCm: the full hsaco table (runtime/CMakeLists.txt PLOW_GFX950_HSACO).
          # gfx942 carries the same MXFP4/K3 object rows as the canonical CMake
          # table. The CDNA3 bodies and register cliffs are gated by that table.
          plow-interp-gfx950 = mkHsaco "gfx950" [ ];
          plow-interp-gfx942 = mkHsaco "gfx942" [ ];
          # CUDA: the served cubin tables (PLOW_SM120_CUBIN / PLOW_SM90A_CUBIN),
          # fp8-KV twins included, built the fast-prefill way.
          plow-interp-sm120a = mkNvCubin "sm120a" [
            "-DPLOW_SM120_CUBIN=ON"
            "-DPLOW_SM120_CUBIN_FP8KV=ON"
            "-DPLOW_FP8_KV_FASTPF=ON"
          ];
          plow-interp-sm90a = mkNvCubin "sm90a" [
            "-DPLOW_SM90A_CUBIN=ON"
            # The device sampler's -arch; its sm_120a default does not load on Hopper.
            "-DPLOW_CUBIN_ARCH=sm_90a"
            "-DPLOW_SM120_CUBIN_FP8KV=ON"
            "-DPLOW_FP8_KV_FASTPF=ON"
          ];
          # Every flavour under one root: hsaco/<gfx-arch>/*.elf + cubin/*.cubin.
          plow-interp = pkgs.symlinkJoin {
            name = "plow-interp";
            # Both NVIDIA packages write cubin/sample_sm120.cubin; the first path wins, so the
            # joined tree keeps the sm_120a sampler it always had.
            paths = [
              plow-interp-gfx942
              plow-interp-gfx950
              plow-interp-sm120a
              plow-interp-sm90a
            ];
          };
        })
        // {
          # --- release assets --------------------------------------------------
          #
          # A runtime release is a tarball per platform triple, named
          # `<semver>+<commit>`, plus the sha256 a client verifies it against.
          # A registry records these in `v1/plow-runtime/index.json`, which a `plowrt`
          # client reads.
          #
          # `dist` is in every feature set: the released binary is exactly the
          # one that can `pull`. `serve` still performs no network I/O — that is
          # a property of the code path, not of the build, and CI asserts it.
          #
          # Every system has one: a Mac publishes its own `aarch64-apple-darwin`
          # release (CPU + dist; the GPU features are Linux-only), which is what
          # `install.sh` fetches there.
          plowrt-release = mkRelease {
            features = lib.optionals isLinux [ "cuda" "hsa" ]
              ++ lib.optionals isDarwin [ "metal" ] ++ [ "cpu" "dist" ];
          };
        }
        // lib.optionalAttrs (system == "x86_64-linux") {
          # A fully static, CPU-only runtime. `docs/BUILD.md` already establishes
          # why this cannot be the default: a `crt-static` binary cannot `dlopen`,
          # so a static GPU build makes the GPU path dead code. It exists for
          # hosts where a glibc floor is the problem and no GPU is the answer.
          plowrt-release-static = mkRelease {
            features = [ "dist" ];
            target = "x86_64-unknown-linux-musl";
            rustPlatform = pkgs.pkgsStatic.rustPlatform;
            suffix = "-static";
          };

          # The aarch64 Linux release, cross-built here so one CI runner
          # publishes every Linux triple of a version from one commit.
          plowrt-release-aarch64 = mkRelease {
            features = [ "cuda" "hsa" "cpu" "dist" ];
            target = "aarch64-unknown-linux-gnu";
            rustPlatform = pkgs.pkgsCross.aarch64-multiplatform.rustPlatform;
          };

          # Cross-built from x86_64-linux; tests can't run on the build host.
          plowrt-aarch64 = pkgs.pkgsCross.aarch64-multiplatform.rustPlatform.buildRustPackage {
            pname = "plowrt-aarch64";
            version = cargoVersion;
            inherit src cargoLock;
            buildFeatures = [ "cuda" "hsa" ];
            cargoBuildFlags = [ "--package" "plowrt" ];
            doCheck = false;
            postInstall = "mv $out/bin/plowrt $out/bin/plowrt-aarch64";
          };
        });

      apps = forAll (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.plowrt}/bin/plowrt";
        };
        bump = {
          type = "app";
          program = "${self.packages.${system}.bump}/bin/plow-bump";
        };
      });

      # `nix flake check`: compiler + runtime everywhere; the C core (whose ctest
      # suite runs as part of its build) on Linux. The interp flavours are `nix
      # build` targets, not checks — they pull the multi-GB GPU toolchains.
      checks = forAll (system:
        let
          p = self.packages.${system};
          pkgs = pkgsFor system;
        in
        { inherit (p) plowc plowrt; }
        // nixpkgs.lib.optionalAttrs pkgs.stdenv.isLinux { inherit (p) plow-runtime; });

      devShells = forAll (system:
        let
          pkgs = pkgsFor system;
          gpu = gpuToolsFor pkgs;
          # nixpkgs' ROCm stack is x86_64-linux-only; the GPU dev wiring goes
          # with it. aarch64-linux gets the plain Rust/CMake shell.
          isGpuHost = system == "x86_64-linux";
        in
        {
          # Hosted CI needs the pinned host tools, not the multi-GB GPU SDKs.
          ci = pkgs.mkShell {
            name = "plow-ci";
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.rustfmt
              pkgs.cmake
              pkgs.python3
              pkgs.bash
              pkgs.git
              pkgs.actionlint
            ];
          };

          # The lean-correctness lane on a hosted runner: the CI tools plus the
          # Lean toolchain manager (lean-plow/lean-toolchain pins the version).
          lean = pkgs.mkShell {
            name = "plow-lean";
            inputsFrom = [ self.devShells.${system}.ci ];
            # The approved Linux verifier is built with Lean's bundled Clang.
            # Nixpkgs patches fresh elan installs to use the host GCC instead.
            packages = [ (pkgs.elan.overrideAttrs { patches = []; }) ];
          };

          default = pkgs.mkShell {
            name = "plow-dev";
            PCRE2_SYS_STATIC = "1";
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.rustfmt
              pkgs.clippy
              pkgs.rust-analyzer
              pkgs.sccache
              # The C runtime (runtime/) builds with CMake.
              pkgs.cmake
              # Lean 4 toolchain manager — installs the version pinned by
              # lean-plow/lean-toolchain on first `lake` invocation.
              pkgs.elan
              # Asset publishing: blobs are stored compressed and keyed on the
              # UNCOMPRESSED digest. Producer-side
              # only — a serving host decompresses with the `zstd` crate linked
              # into plowrt under the `dist` feature, and needs neither this nor
              # nix.
              pkgs.zstd
            ] ++ pkgs.lib.optionals isGpuHost [
              # GPU dev requirements (x86_64-linux only; darwin builds plowc and
              # the CPU plowrt, nothing else): hipcc + nvcc from nix, so kernel
              # and interpreter builds need no /opt/rocm or /usr/local/cuda.
              # `rocm` is the full 7.14 SDK: bin/hipcc, bin/rocminfo, lib/llvm.
              gpu.rocm
              gpu.cudatoolkit
              # ROCr's own shared-library dependencies, from nix rather than
              # the system. `plowrt --features hsa` dlopens
              # libhsa-runtime64.so, which needs libelf, libdrm,
              # libnuma and libz. Putting /usr/lib/x86_64-linux-gnu on
              # LD_LIBRARY_PATH to satisfy them does NOT work: the nix-built
              # binary then resolves libc.so.6 to the system glibc 2.35 and
              # dies with `GLIBC_2.39 not found`. Supplying them from nix keeps
              # exactly one glibc in the process. Linux-only: elfutils, libdrm
              # and numactl do not build on darwin, and the GPU path does not
              # exist there anyway.
              pkgs.elfutils
              pkgs.libdrm
              pkgs.numactl
              pkgs.zlib
            ];
            shellHook = ''
              echo "plow dev shell — $(cargo --version)"

              if command -v elan >/dev/null && [ -f lean-plow/lean-toolchain ]; then
                echo "lean toolchain: $(cat lean-plow/lean-toolchain)"
              fi

              export RUSTC_WRAPPER="${pkgs.sccache}/bin/sccache"
              if [ -d /opt/dlami/nvme/tmp ]; then
                export SCCACHE_DIR="''${SCCACHE_DIR:-/opt/dlami/nvme/tmp/sccache}"
              fi
              echo "sccache enabled: $(${pkgs.sccache}/bin/sccache --version 2>/dev/null || echo 'active')"

            '' + pkgs.lib.optionalString isGpuHost ''
              # The GPU toolchains, from nix (ROCm ${rocmVersion},
              # CUDA ${gpu.cudatoolkit.version}). The PLOW_* variables are the
              # override knobs every kernel build script already honors, so
              # scripts/build_gfx942.sh, build_gfx950.sh, build_sm90a_cubin.sh
              # and the cmake served-object targets all pick the nix toolchain
              # with no flags. A system toolchain under /opt can still be
              # selected per-invocation by overriding these.
              export ROCM_PATH=${gpu.rocm}
              export HIP_PATH=${gpu.rocm}
              export CUDA_PATH=${gpu.cudatoolkit}
              export HIP_DEVICE_LIB_PATH=${gpu.hipDeviceLibPath}
              export PLOW_HIPCC=${gpu.rocm}/bin/hipcc
              export PLOW_BUNDLER=${gpu.rocmLlvmBin}/clang-offload-bundler
              export PLOW_READELF=${gpu.rocmLlvmBin}/llvm-readelf
              export PLOW_TOOLCHAIN_LABEL=rocm-${rocmVersion}-nix
              # build_gfx950.sh's host `chat` harness: pair the nix cc with the
              # nix ROCm libs (the system gcc cannot link the nix libhsa — its
              # symbol versions are nix-glibc's).
              export PLOW_HOST_CC=cc
              export LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ]}''${LIBRARY_PATH:+:$LIBRARY_PATH}"
              export PLOW_NVCC=${gpu.cudatoolkit}/bin/nvcc
              export PLOW_NVCC_PATH=${gpu.nvccPath}
              export NVCC_PREPEND_FLAGS='${gpu.nvccCcbin}'

              # mkShell wires nix packages for BUILD time only; a dlopen at run
              # time reads LD_LIBRARY_PATH, so the nix lib dirs go on it
              # explicitly. Deliberately does NOT include
              # /usr/lib/x86_64-linux-gnu — see the package list above.
              # Without this, ROCr's libelf is simply not found and
              # `--features hsa` falls back to the CPU backend — which looks
              # like "no GPU on this box" rather than a missing library.
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [
                pkgs.elfutils pkgs.libdrm pkgs.numactl pkgs.zlib
                gpu.rocm
                # ROCr is C++; libstdc++ must come from the SAME toolchain as
                # the rest of the process, not from /usr.
                pkgs.stdenv.cc.cc.lib
              ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              if [ -e /dev/kfd ]; then
                echo "amd gpu: $(ls /dev/dri/renderD* 2>/dev/null | wc -l) render node(s), ROCm ${rocmVersion} (nix)"
              fi
            '';
          };

        }
        # `nix develop .#rocm10`: the default shell with the ROCm 10.0 compiler for
        # object builds (hipcc, bundler, readelf, device bitcode); runtime stays 7.14.1.
        // pkgs.lib.optionalAttrs isGpuHost {
          rocm10 = self.devShells.${system}.default.overrideAttrs (old: {
            name = "plow-dev-rocm10";
            shellHook = old.shellHook + ''
              export ROCM_PATH=${gpu.rocm10}
              export HIP_PATH=${gpu.rocm10}
              export HIP_DEVICE_LIB_PATH=${gpu.hip10DeviceLibPath}
              export PLOW_HIPCC=${gpu.rocm10}/bin/hipcc
              export PLOW_BUNDLER=${gpu.rocm10LlvmBin}/clang-offload-bundler
              export PLOW_READELF=${gpu.rocm10LlvmBin}/llvm-readelf
              export PLOW_TOOLCHAIN_LABEL=rocm-${gpu.rocm10Version}-nix
              export PATH=${gpu.rocm10}/bin:$PATH
              echo "compiler: ROCm ${gpu.rocm10Version} (nix, apt prerelease); runtime libs: ROCm ${rocmVersion}"
            '';
          });
        }
        // {
          speech-eval =
            let
              scoringPython = pkgs.python3.withPackages (ps: [ ps.jiwer ps.zhon ]);
            in
            self.devShells.${system}.default.overrideAttrs (old: {
              name = "plow-speech-eval";
              # Keep the reference interpreter and its vendor-library loader.
              shellHook = old.shellHook + ''
                export PYTHONPATH="${scoringPython}/${pkgs.python3.sitePackages}''${PYTHONPATH:+:$PYTHONPATH}"
              '';
            });
        }
        # Weight quantization: everywhere except legacy x86_64-darwin, where
        # nixpkgs' torch/arrow stack is marked broken and even *evaluating* the
        # shell fails `nix flake check --all-systems`.
        // pkgs.lib.optionalAttrs (system != "x86_64-darwin") {
          # Weight quantization only. SEPARATE from `default` on purpose.
          #
          # `perf-data/tools/quantize_fp8.py` needs torch for
          # `torch.float8_e4m3fn`: that dtype's RTN+saturate rounding is the
          # reference the emitted fp8 twins are DEFINED against, so
          # approximating it would silently shift every fp8 weight.
          #
          # But torch drags triton, tensorboard and a multi-GB closure. Putting
          # it in `default` made every OTHER task in this repo — a cargo build,
          # a cmake run, a test — re-evaluate the devshell and block on that
          # fetch. Measured: it cost concurrent work several dead build cycles
          # for a dependency none of it uses. A shell is a per-task tool, not a
          # place to accumulate everything anyone needs.
          #
          #   nix develop .#quantize --command python3 \
          #       perf-data/tools/quantize_fp8.py <hf-dir>
          #
          # From nix rather than pip because PyPI is unreachable from this box
          # (`pip download numpy` and `curl https://pypi.org/simple/` both time
          # out, while huggingface.co returns 200 — the block is selective).
          # cache.nixos.org is reachable and torch is fully cached there: 302
          # MiB fetched, zero paths built.
          quantize = pkgs.mkShell {
            name = "plow-quantize";
            packages = [
              (pkgs.python3.withPackages (ps: [
                ps.torch
                ps.safetensors
                ps.numpy
                # Kimi-K3 ships a tiktoken model; its tokenizer conversion
                # verifies every sampled id against the reference decoder.
                ps.tiktoken
                # scripts/glm52_prep_full.py reads the checkpoint's config.json
                # through `transformers.AutoConfig`. GLM-5.2's full-model weight
                # repack is a ~750 GB CPU/IO job and this shell is where it runs;
                # without this it dies on `No module named 'transformers'` after
                # the flake has already been evaluated.
                ps.transformers
              ]))
            ];
            shellHook = ''
              echo "plow quantize shell — $(python3 -c 'import torch; print("torch", torch.__version__)')"
            '';
          };
        }
        # The generated-kernel catalog's generator (scripts/gen_kernels/build_catalog.py).
        # gen_kernels.json pins each body by sha256, so the generator must be exactly the one
        # that tuned it: TileLang 0.1.12 with its tested apache-tvm-ffi 0.1.11 and z3 4.15.4
        # (nixpkgs carries newer ones, outside tilelang's declared bounds), all PyPI wheels by
        # hash. torch is only imported (tilelang preloads it); no GPU is needed for `build`.
        #   nix develop .#tilelang --command python3 scripts/gen_kernels/build_catalog.py build OUT
        // pkgs.lib.optionalAttrs isGpuHost {
          tilelang = let
            py = pkgs.python3Packages;
            wheel = { pname, version, url, sha256, deps ? [ ], libs ? [ ] }:
              py.buildPythonPackage {
                inherit pname version;
                format = "wheel";
                src = pkgs.fetchurl { inherit url sha256; };
                nativeBuildInputs = [ pkgs.autoPatchelfHook ];
                buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ] ++ libs;
                dependencies = deps;
                # The wheels' RUNPATHs reach sibling packages through $ORIGIN/../../<pkg>/lib,
                # which separate store paths break; resolve them explicitly instead.
                preFixup = pkgs.lib.concatMapStrings (d: ''
                  addAutoPatchelfSearchPath ${d}/${pkgs.python3.sitePackages}
                '') libs;
                dontCheckRuntimeDeps = true;
                pythonImportsCheck = [ ];
              };
            tvmFfi = wheel {
              pname = "apache-tvm-ffi";
              version = "0.1.11";
              url = "https://files.pythonhosted.org/packages/4d/18/95569107ee83619d61a3bb0d28743a0599f85c5161981e3e098c82c2b185/apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
              sha256 = "2843f084cdc94dedacd8b257a395a2b71b8a3dc7fc99711b148bf1d161983128";
              deps = [ py.typing-extensions ];
            };
            z3 = wheel {
              pname = "z3-solver";
              version = "4.15.4.0";
              url = "https://files.pythonhosted.org/packages/21/c9/bb51a96af0091324c81b803f16c49f719f9f6ea0b0bb52200f5c97ec4892/z3_solver-4.15.4.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl";
              sha256 = "7e103a6f203f505b8b8b8e5c931cc407c95b61556512d4921c1ddc0b3f41b08e";
            };
            tilelang = wheel {
              pname = "tilelang";
              version = "0.1.12";
              url = "https://files.pythonhosted.org/packages/d1/53/f281a0bd9ee7e03d6a97828fc0e443321ed26ea2b0bd74bf9f1d9451d30f/tilelang-0.1.12-cp38-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
              sha256 = "bbeb5573cbe2544a51a5c9a6cc737c5e3b5c2d95411caa3687fd9b08eb9d5f97";
              deps = [ tvmFfi z3 py.torch py.cloudpickle py.ml-dtypes py.numpy py.psutil py.tqdm py.typing-extensions ];
              libs = [ tvmFfi z3 ];
            };
          in pkgs.mkShell {
            name = "plow-tilelang";
            packages = [ (pkgs.python3.withPackages (_: [ tilelang ])) gpu.cudatoolkit ];
            shellHook = ''
              export PLOW_NVCC=${gpu.cudatoolkit}/bin/nvcc
              export PLOW_NVCC_PATH=${gpu.nvccPath}
              export NVCC_PREPEND_FLAGS='${gpu.nvccCcbin}'
              export CUDA_HOME=${gpu.cudatoolkit}
              # tilelang.compile's own nvcc call takes its host compiler from CXX.
              export CXX=${gpu.cuda.backendStdenv.cc}/bin/c++
              export TILELANG_DISABLE_CACHE=1
              # torch-c-dlpack-ext is an optional, torch-ABI-specific accelerator; not used here.
              export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
              echo "plow tilelang shell — tilelang $(python3 -c 'import importlib.metadata as m; print(m.version("tilelang"))')"
            '';
          };
        }
        # vllm is OPTIONAL: a comparison/baseline tool, not a build input, and
        # its closure is torch-sized. Same per-task-shell rule as `quantize`:
        #   nix develop .#vllm
        // pkgs.lib.optionalAttrs isGpuHost {
          vllm = let
            xgrammarClient = pkgs.python3Packages.xgrammar.overridePythonAttrs (old: {
              version = "0.2.3";
              src = pkgs.fetchFromGitHub {
                owner = "mlc-ai";
                repo = "xgrammar";
                tag = "v0.2.3";
                fetchSubmodules = true;
                hash = "sha256-bznSz1fOCCGFR3NsuXm5eWo7EXrvBrFavEllC5+vDHM=";
              };
              patches = [ ];
              doCheck = false;
              build-system = old.build-system ++ [ pkgs.python3Packages.apache-tvm-ffi ];
              dependencies = old.dependencies ++ [
                pkgs.python3Packages.apache-tvm-ffi
                pkgs.python3Packages.typing-extensions
              ];
            });
            # `vllm bench serve` is a pure HTTP client. Building vLLM's CPU
            # execution extension is unnecessary here and currently fails
            # against nixpkgs' newer Torch API. Keep the upstream Python client
            # and its declared dependencies, but omit only the server extension.
            vllmClient = pkgs.python3Packages.vllm.overridePythonAttrs (old: {
              version = "0.27.0";
              src = pkgs.fetchFromGitHub {
                owner = "vllm-project";
                repo = "vllm";
                rev = "v0.27.0";
                hash = "sha256-ksKzkMDZGbqramOydhW49DU+p4lBteaAvvTKEjHfEAs=";
              };
              patches = [ ];
              postPatch = "";
              pyproject = null;
              format = "other";
              dontBuild = true;
              doCheck = false;
              pythonImportsCheck = [ ];
              dependencies = map
                (dep: if (dep.pname or "") == "xgrammar" then xgrammarClient else dep)
                old.dependencies;
              installPhase = ''
                runHook preInstall
                site="$out/${pkgs.python3.sitePackages}"
                mkdir -p "$site" "$site/vllm-0.27.0.dist-info" "$out/bin"
                cp -r vllm "$site/"
                cat > "$site/vllm/_version.py" <<'EOF'
                __version__ = "0.27.0"
                __version_tuple__ = (0, 27, 0)
                EOF
                cat > "$site/vllm-0.27.0.dist-info/METADATA" <<'EOF'
                Metadata-Version: 2.1
                Name: vllm
                Version: 0.27.0
                EOF
                cat > "$out/bin/vllm" <<'EOF'
                #!/usr/bin/env python3
                from vllm.entrypoints.cli.main import main
                main()
                EOF
                chmod +x "$out/bin/vllm"
                runHook postInstall
              '';
            });
          in pkgs.mkShell {
            name = "plow-vllm-client";
            packages = [
              (pkgs.python3.withPackages (_: [ vllmClient ]))
              pkgs.jq
              pkgs.curl
            ];
            shellHook = ''
              echo "plow vllm client shell — $(python3 -c 'import vllm; print(vllm.__version__)')"
            '';
          };
        });
    };
}
