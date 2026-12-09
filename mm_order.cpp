#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Matrix = std::vector<float>;

float get(const Matrix& M, int row, int col, int n) {
    return M[row * n + col];
}

void set_value(Matrix& M, int row, int col, int n, float value) {
    M[row * n + col] = value;
}

void initialize_matrix(Matrix& M, unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);

    for (float& value : M) {
        value = distribution(generator);
    }
}

void clear_matrix(Matrix& M) {
    std::fill(M.begin(), M.end(), 0.0f);
}

void trace_multiplication(
    int i,
    int j,
    int k,
    int n,
    float a,
    float b,
    float product,
    const char* accumulator,
    float accumulated_value
) {
    std::cout << "  i=" << i << ", j=" << j << ", k=" << k
              << ": A[" << i << "," << k << "] (flat " << i * n + k
              << ")=" << a << " * B[" << k << "," << j << "] (flat "
              << k * n + j << ")=" << b << " = " << product << "; "
              << accumulator << "[" << i << "," << j << "] (flat "
              << i * n + j << ") is now " << accumulated_value << "\n";
}

// Loop order: i-j-k
void matmul_ijk(
    const Matrix& A,
    const Matrix& B,
    Matrix& C,
    int n,
    bool trace
) {
    clear_matrix(C);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;

            for (int k = 0; k < n; k++) {
                float a = get(A, i, k, n);
                float b = get(B, k, j, n);
                float product = a * b;
                sum += product;

                if (trace) {
                    trace_multiplication(
                        i, j, k, n, a, b, product, "sum", sum
                    );
                }
            }

            set_value(C, i, j, n, sum);
        }
    }
}

// Loop order: i-k-j
void matmul_ikj(
    const Matrix& A,
    const Matrix& B,
    Matrix& C,
    int n,
    bool trace
) {
    clear_matrix(C);

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            float aik = get(A, i, k, n);

            for (int j = 0; j < n; j++) {
                float bkj = B[k * n + j];
                float product = aik * bkj;
                C[i * n + j] += product;

                if (trace) {
                    trace_multiplication(
                        i, j, k, n, aik, bkj, product, "C", C[i * n + j]
                    );
                }
            }
        }
    }
}

void show_small_matrix_trace() {
    constexpr int n = 2;
    const Matrix A = {1.0f, 2.0f, 3.0f, 4.0f};
    const Matrix B = {5.0f, 6.0f, 7.0f, 8.0f};
    Matrix C(n * n);

    std::cout << "2 x 2 row-major trace (A=[1 2; 3 4], B=[5 6; 7 8])\n";
    std::cout << "i-j-k traversal:\n";
    matmul_ijk(A, B, C, n, true);

    std::cout << "i-k-j traversal:\n";
    matmul_ikj(A, B, C, n, true);
    std::cout << "\n";
}

double checksum(const Matrix& M) {
    double result = 0.0;

    for (float value : M) {
        result += value;
    }

    return result;
}

double maximum_difference(const Matrix& X, const Matrix& Y) {
    double difference = 0.0;

    for (std::size_t i = 0; i < X.size(); i++) {
        difference = std::max(
            difference,
            std::abs(static_cast<double>(X[i]) -
                     static_cast<double>(Y[i]))
        );
    }

    return difference;
}

template <typename Function>
double measure_milliseconds(
    Function function,
    const Matrix& A,
    const Matrix& B,
    Matrix& C,
    int n,
    int repetitions
) {
    // Warm-up run
    function(A, B, C, n, false);

    auto start = std::chrono::steady_clock::now();

    for (int r = 0; r < repetitions; r++) {
        function(A, B, C, n, false);
    }

    auto end = std::chrono::steady_clock::now();

    double total_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    return total_ms / repetitions;
}

int main(int argc, char* argv[]) {
    int n = 256;
    int repetitions = 3;

    if (argc >= 2) {
        n = std::stoi(argv[1]);
    }

    if (argc >= 3) {
        repetitions = std::stoi(argv[2]);
    }

    if (n <= 0 || repetitions <= 0) {
        std::cerr << "Matrix size and repetitions must be positive.\n";
        return 1;
    }

    std::cout << "Matrix size: " << n << " x " << n << "\n";
    std::cout << "Repetitions: " << repetitions << "\n\n";

    show_small_matrix_trace();

    std::size_t elements =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    Matrix A(elements);
    Matrix B(elements);
    Matrix C_ijk(elements);
    Matrix C_ikj(elements);

    initialize_matrix(A, 1);
    initialize_matrix(B, 2);

    double time_ijk = measure_milliseconds(
        matmul_ijk, A, B, C_ijk, n, repetitions
    );

    double time_ikj = measure_milliseconds(
        matmul_ikj, A, B, C_ikj, n, repetitions
    );

    double checksum_ijk = checksum(C_ijk);
    double checksum_ikj = checksum(C_ikj);
    double difference = maximum_difference(C_ijk, C_ikj);

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "i-j-k time: " << time_ijk << " ms\n";
    std::cout << "i-k-j time: " << time_ikj << " ms\n\n";

    std::cout << "i-j-k checksum: " << checksum_ijk << "\n";
    std::cout << "i-k-j checksum: " << checksum_ikj << "\n";
    std::cout << "Maximum result difference: " << difference << "\n\n";

    std::cout << "Speedup of i-k-j over i-j-k: "
              << time_ijk / time_ikj << "x\n";

    return 0;
}