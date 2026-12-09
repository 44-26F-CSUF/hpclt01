# Matrix Multiplication Loop-Order Experiment

This lab compares two loop orders for multiplying square matrices:

- **i-j-k** (`matmul_ijk`)
- **i-k-j** (`matmul_ikj`)

Both calculate the same matrix product using \(O(n^3)\) arithmetic operations. The matrices are stored in row-major order, so the loop order can affect how efficiently the CPU accesses memory.

## Build on Ubuntu Linux / WSL

Install the GNU C++ compiler and standard build tools if they are not already installed:

```bash
sudo apt update
sudo apt install build-essential
```

```bash
g++ -std=c++17 -O3 -Wall -Wextra -pedantic mm_order.cpp -o build/mm_order
g++ -std=c++17 -O0 -Wall -Wextra -pedantic mm_order.cpp -o build/mm_order_unoptimized
```

## Run

The program accepts an optional matrix size and repetition count. Defaults are `256` and `3`:

```bash
./build/mm_order [matrix-size] [repetitions]
```

For example, run each matrix size with both builds:

```bash
./build/mm_order 128 3
./build/mm_order 256 3
./build/mm_order 512 3

./build/mm_order_unoptimized 128 3
./build/mm_order_unoptimized 256 3
./build/mm_order_unoptimized 512 3
```

The program reports the average time per multiplication, checksums, the maximum element-wise difference between results, and the speedup of **i-k-j** over **i-j-k**. Because matrix values and accumulation use `float`, rounding occurs during calculations; the two loop orders add terms in different orders, so small differences in the checksums and results are expected. Values are printed to three decimal places, so very small differences may appear as `0.000`. A speedup above `1x` means **i-k-j** was faster. Timings depend on the machine and system load; run each case more than once and compare results on the same machine.

Each run also prints a 2 x 2 example trace showing the changing loop indices, row-major element offsets, and partial result for both loop orders. This trace runs separately from the benchmark timings.

## Discuss

Record your measurements, then answer:

1. Which loop ordering was faster on your computer?
2. How much speedup did it achieve?
3. Why can the two versions have different performance even though both perform \(O(n^3)\) operations? Consider row-major storage and memory access patterns.
4. What happens to execution time when you change `n` from 128 to 256 to 512?
5. What happens when you compile with optimization enabled (`-O3`) versus disabled (`-O0`)?