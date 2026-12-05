#include "common.hpp"
#include "matmul_kernels.hpp"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <omp.h>

// Observe the runtime team size before measurements.
// Printing stays outside the parallel region.
int check_team_size()
{
    int actual = 0;

    #pragma omp parallel default(none) shared(actual)
    {
        #pragma omp single
        {
            actual = omp_get_num_threads();
        }
    }

    return actual;
}

int main(int argc, char** argv)
{
    try
    {
        if (argc < 6 || argc > 8)
        {
            std::cerr
                << "Usage: matmul_openmp N threads tile repetitions "
                << "output.csv [selection] [order]\n"
                << "Selection: all, parallel, or an implementation name\n"
                << "Order: forward or reverse\n";
            return 1;
        }

        const int n = positive(argv[1]);
        const int requested_threads = positive(argv[2]);
        const int tile = positive(argv[3]);
        const int repetitions = positive(argv[4]);

        const std::filesystem::path output_path(argv[5]);
        const std::string selection =
            argc >= 7 ? argv[6] : "all";
        const std::string order =
            argc >= 8 ? argv[7] : "forward";

        const char* names[] = {
            "seq_ijk",
            "omp_ijk",
            "seq_ikj",
            "omp_ikj",
            "blocked_seq",
            "blocked_omp"
        };

        if (order != "forward" && order != "reverse")
        {
            throw std::runtime_error(
                "Order must be forward or reverse.");
        }

        std::vector<int> methods;

        for (int method = 0; method < 6; ++method)
        {
            const bool parallel = (method % 2 == 1);

            if (selection == "all" ||
                (selection == "parallel" && parallel) ||
                selection == names[method])
            {
                methods.push_back(method);
            }
        }

        if (methods.empty())
        {
            throw std::runtime_error(
                "Unknown implementation selection.");
        }

        if (order == "reverse")
        {
            std::reverse(methods.begin(), methods.end());
        }

        if (std::filesystem::exists(output_path))
        {
            throw std::runtime_error(
                "Output file already exists. "
                "Choose a new filename to preserve evidence.");
        }

        omp_set_dynamic(0);
        omp_set_num_threads(requested_threads);

        const int actual_threads = check_team_size();

        if (actual_threads != requested_threads)
        {
            throw std::runtime_error(
                "Requested and observed team sizes differ: requested=" +
                std::to_string(requested_threads) +
                ", observed=" + std::to_string(actual_threads));
        }

        std::cout
            << "Matrix dimension: " << n
            << "\nRequested threads: " << requested_threads
            << "\nObserved parallel team: " << actual_threads
            << "\nTile: " << tile
            << "\nMeasured repetitions: " << repetitions
            << "\nSelection: " << selection
            << "\nOrder: " << order
            << "\nOpenMP macro: " << _OPENMP << '\n';

        std::ofstream csv(output_path);

        if (!csv)
        {
            throw std::runtime_error(
                "Cannot open output CSV. Check its parent folder.");
        }

        csv << "implementation,n,threads,requested_threads,tile,"
               "trial,scope,seconds,gflops,max_abs_error,"
               "execution_order\n";

        csv << std::scientific << std::setprecision(12);

        const Matrix a = input(n, 42);
        const Matrix b = input(n, 43);
        Matrix c(static_cast<std::size_t>(n) * n);

        std::cout
            << "Calculating double-precision reference "
            << "outside benchmark timers..."
            << std::endl;

        const auto expected = reference(a, b, n);

        for (std::size_t position = 0;
             position < methods.size(); ++position)
        {
            const int method = methods[position];
            const bool parallel = (method % 2 == 1);
            const int workers = parallel ? actual_threads : 1;
            const int recorded_tile = method >= 4 ? tile : 0;

            // One unmeasured warmup and correctness check.
            multiply(a, b, c, n, method, tile);
            validate(c, expected);

            std::cout
                << names[method]
                << ": warmup correctness PASS"
                << std::endl;

            double total_seconds = 0.0;

            for (int trial = 0; trial < repetitions; ++trial)
            {
                const auto start =
                    std::chrono::steady_clock::now();

                // Includes C reset, algorithm dispatch,
                // multiplication and any OpenMP fork/join.
                multiply(a, b, c, n, method, tile);

                const auto stop =
                    std::chrono::steady_clock::now();

                const double seconds =
                    std::chrono::duration<double>(
                        stop - start).count();

                if (!std::isfinite(seconds) || seconds <= 0.0)
                {
                    throw std::runtime_error(
                        "Invalid measured duration.");
                }

                // Validation is outside the measured interval.
                const double maximum_error =
                    validate(c, expected);

                const double gflops =
                    2.0 * n * n * n / (seconds * 1e9);

                csv
                    << names[method] << ','
                    << n << ','
                    << workers << ','
                    << requested_threads << ','
                    << recorded_tile << ','
                    << trial << ','
                    << "compute_with_zero" << ','
                    << seconds << ','
                    << gflops << ','
                    << maximum_error << ','
                    << position << '\n';

                total_seconds += seconds;
            }

            csv.flush();

            if (!csv)
            {
                throw std::runtime_error(
                    "Failed while writing the CSV.");
            }

            std::cout
                << names[method]
                << ": all measured trials PASS\n"
                << "  Mean time: "
                << total_seconds / repetitions
                << " seconds\n";
        }

        std::cout
            << "Results saved to: " << output_path.string()
            << '\n';

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}