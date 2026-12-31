// A mass matrix that takes memory from the heap TIMES times for every batch.
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

#include <fem/sdk.hpp>

#ifdef OWN_NEW
// Some forms only: the others must go on to these.
void* operator new(std::size_t n) {
    auto* p = static_cast<std::max_align_t*>(std::malloc(n + sizeof(std::max_align_t)));
    if (p == nullptr) throw std::bad_alloc();
    return p + 1;
}
void operator delete(void* p) noexcept {
    if (p != nullptr) std::free(static_cast<std::max_align_t*>(p) - 1);
}
#endif

namespace {
/// The compiler must not see that nobody uses the memory.
void* volatile sink;

/// Not inlined: a compiler that unrolls the loop around it would make several places of it.
[[gnu::noinline]] void one_place() {
    auto* p = new double[8];
    sink = p;
    delete[] p;
}

void check(bool ok, const char* what) {
    if (!ok) throw fem::Error("test.mass.memory", fem::Category::internal, what);
}

[[maybe_unused]] void every_form() {
    const auto at = [](void* p, std::size_t align) {
        check(p != nullptr && reinterpret_cast<std::uintptr_t>(p) % align == 0, "misplaced memory");
        sink = p;
        return p;
    };
    const auto a = std::align_val_t{256};
    const auto& no = std::nothrow;
    // Of size 0 too, and of a size that is no multiple of the alignment.
    ::operator delete(at(::operator new(0), 16));
    ::operator delete[](at(::operator new[](24), 16));
    ::operator delete(at(::operator new(24, no), 16), no);
    ::operator delete[](at(::operator new[](24, no), 16), no);
    ::operator delete(at(::operator new(300, a), 256), a);
    ::operator delete[](at(::operator new[](0, a), 256), a);
    ::operator delete(at(::operator new(300, a, no), 256), a, no);
    ::operator delete[](at(::operator new[](300, a, no), 256), a, no);

    volatile std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
    check(::operator new(huge, no) == nullptr, "too much memory");
    check(::operator new[](huge, a, no) == nullptr, "too much aligned memory");
    try {
        sink = ::operator new(huge);
        check(false, "no std::bad_alloc");
    } catch (const std::bad_alloc&) {
    }
}
}  // namespace

struct Mass : fem::Formulation {
    void eval_cells(fem::Ctx& ctx, const fem::CellBatch& b, fem::LocalOut& out) const override {
        const auto w = b.weights_detj();
        const auto n = b.basis(b.test_field());
        const auto g = b.grad_basis();
        const auto work = ctx.scratch<double>(100000);
        work[0] = g(0, 0, 0, 0);
        auto m = out.matrices();
        if (out.wants_vectors()) out.vectors();
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q)
                for (std::size_t i = 0; i < b.nbasis(); ++i)
                    for (std::size_t j = 0; j < b.nbasis(); ++j) m(c, i, j) += w(c, q) * n(q, i) * n(q, j);
        for (int i = 0; i < TIMES; ++i) one_place();
#ifdef EVERY_FORM
        every_form();
#endif
    }
};

FEM_MODULE(Mass)
