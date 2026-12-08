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

// Loop order: i-j-k
void matmul_ijk(
    const Matrix& A,
    const Matrix& B,
    Matrix& C,
    int n
) {
    clear_matrix(C);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;

            for (int k = 0; k < n; k++) {
                sum += get(A, i, k, n) * get(B, k, j, n);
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
    int n
) {
    clear_matrix(C);

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            float aik = get(A, i, k, n);

            for (int j = 0; j < n; j++) {
                C[i * n + j] += aik * B[k * n + j];
            }
        }
    }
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
    function(A, B, C, n);

    auto start = std::chrono::steady_clock::now();

    for (int r = 0; r < repetitions; r++) {
        function(A, B, C, n);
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