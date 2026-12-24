# Installing

There are no packages yet, so everything is built from the source. It takes a few minutes.

## The kernel

You need [Rust](https://rustup.rs) 1.89 or newer, a C compiler and the HDF5 library:

```sh
sudo apt-get install build-essential libhdf5-dev   # Debian, Ubuntu
brew install hdf5                                  # macOS
```

On macOS, tell the build where HDF5 is: `export HDF5_DIR=$(brew --prefix hdf5)`. Then:

```sh
git clone https://github.com/justaskedwhy/fem-kernel
cd fem-kernel
cargo build --release -p fem-cli     # the program: target/release/fem
cargo xtask modules --release        # the reference modules, where fem finds them
export PATH=$PWD/target/release:$PATH
fem doctor
```

`fem doctor` looks for everything a run needs and says what to do about what is missing. The
SDKs and ParaView may be: only some commands need them. `fem modules list` shows twelve
modules whose names start with `fem.ref`. To put the
program somewhere else, copy `target/release/fem` to `<folder>/bin` and `target/share` to
`<folder>/share`.

To look at results, install [ParaView](https://www.paraview.org) 5.11 or newer.

To run the kernel's own tests, use

```sh
FEM_SKIP_LARGE_TESTS=1 cargo test
```

The variable leaves out one test that makes an array of more than 4 GiB. It needs that much
memory and about 9 GiB in the temporary folder, too much for many laptops.

## The Python SDK

The SDK is not on PyPI yet. For modules in Python, 3.10 or newer, install it from the folder
of the kernel:

```sh
pip install ./sdk/python
```

For a wheel that you can install elsewhere: `pip install maturin`, then
`maturin build --release --manifest-path sdk/python/Cargo.toml --out dist`.

## The C++ SDK

For modules in C++, with GCC 10.4, Clang 14 or Apple Clang 15 or newer, and CMake 3.24:

```sh
cmake -S sdk/cpp -B target/cpp -DCMAKE_INSTALL_PREFIX=$HOME/fem-sdk
cmake --build target/cpp -j
cmake --install target/cpp
export CMAKE_PREFIX_PATH=$HOME/fem-sdk
```
