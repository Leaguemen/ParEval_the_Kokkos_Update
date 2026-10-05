#include "../../../drivers/cpp/benchmarks/search/35_search_search_for_last_struct_by_key/kokkos.cc"
#include <stdexcept>

int main(int argc, char **argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    Context *ctx = init();
    for (int trial = 0; trial < 3; ++trial) {
        // Dereference every title on the device, including its terminating zero.
        // A shallow copy of std::string::c_str() pointers fails this check on CUDA.
        auto books = ctx->books;
        Kokkos::View<unsigned long long*> checksums("checksums", books.extent(0));
        Kokkos::parallel_for("readBookTitles", books.extent(0),
            KOKKOS_LAMBDA(size_t i) {
                unsigned long long checksum = 0;
                for (const char *p = books(i).title; *p; ++p) {
                    checksum = checksum * 31 + static_cast<unsigned char>(*p);
                }
                checksums(i) = checksum;
            });
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, checksums);
        for (size_t i = 0; i < books.extent(0); ++i) {
            unsigned long long expected = 0;
            for (unsigned char c : ctx->titles[i]) expected = expected * 31 + c;
            if (host(i) != expected) throw std::runtime_error("Title copy mismatch");
        }
        if (!validate(ctx)) throw std::runtime_error("Book validation failed");
        reset(ctx);
    }
    destroy(ctx);
}
