#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
namespace real_space_simd
{
template <std::size_t Rank>
void run_rank(std::size_t threads, std::size_t only_count);
}
int main(int argc, char** argv)
{
    const std::size_t threads = argc > 1 ? std::stoul(argv[1]) : 1;
    const std::size_t count   = argc > 2 ? std::stoul(argv[2]) : 0;
    std::cout << std::setprecision(12)
              << "precision,representation,rank,derivative,stage,sources,batch_size,traversal_"
                 "threads,vector_width,method,seconds,relative_max_error\n";
    [&]<std::size_t... R>(std::index_sequence<R...>)
    { (real_space_simd::run_rank<R>(threads, count), ...); }(std::make_index_sequence<6>{});
}
