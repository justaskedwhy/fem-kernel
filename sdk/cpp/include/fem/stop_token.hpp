#pragma once
/// `fem::stop_token` is `std::stop_token` where the standard library has it.
/// libc++ before LLVM 20, and so Apple Clang 15 and 16, does not: there it is a
/// small class with the same questions.
#include <atomic>
#include <memory>
#include <version>

#if defined(__cpp_lib_jthread)
#include <stop_token>
#endif

namespace fem {

#if defined(__cpp_lib_jthread)
using std::stop_source;
using std::stop_token;
#else
class stop_token {
public:
    stop_token() = default;
    bool stop_requested() const noexcept { return flag_ && flag_->load(); }
    bool stop_possible() const noexcept { return flag_ != nullptr; }

private:
    friend class stop_source;
    explicit stop_token(std::shared_ptr<const std::atomic<bool>> f) : flag_(std::move(f)) {}
    std::shared_ptr<const std::atomic<bool>> flag_;
};

class stop_source {
public:
    stop_token get_token() const noexcept { return stop_token(flag_); }
    bool request_stop() noexcept { return !flag_->exchange(true); }
    bool stop_requested() const noexcept { return flag_->load(); }

private:
    std::shared_ptr<std::atomic<bool>> flag_ = std::make_shared<std::atomic<bool>>(false);
};
#endif

}  // namespace fem
