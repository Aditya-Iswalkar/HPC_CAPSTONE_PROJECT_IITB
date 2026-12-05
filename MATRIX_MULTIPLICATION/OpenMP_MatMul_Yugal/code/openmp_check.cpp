#include <iostream>
#include <omp.h>

int main()
{
    constexpr int requested_threads = 4;
    constexpr int limit = 10000;

    int actual_threads = 0;
    long long sum = 0;

    omp_set_dynamic(0);

    #pragma omp parallel num_threads(requested_threads) \
        default(none) shared(actual_threads) \
        reduction(+:sum)
    {
        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
        }

        #pragma omp for schedule(static)
        for (int i = 1; i <= limit; ++i)
        {
            sum += i;
        }
    }

    const long long expected =
        static_cast<long long>(limit) * (limit + 1) / 2;

    // Printing happens after the parallel region has completed.
    std::cout
        << "Requested threads: " << requested_threads
        << "\nActual threads: " << actual_threads
        << "\nParallel sum: " << sum
        << "\nExpected sum: " << expected << '\n';

    if (actual_threads != requested_threads || sum != expected)
    {
        std::cerr << "OpenMP execution check FAILED.\n";
        return 1;
    }

    std::cout << "OpenMP execution check PASS.\n";
    return 0;
}