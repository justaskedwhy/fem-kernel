#include <fem/codes.hpp>
#include <fem/error.hpp>

#include <array>

namespace fem {

namespace {

struct Entry {
    Category category;
    std::string_view name;
    int number;
};

constexpr std::array<Entry, 8> categories{{
    {Category::invalid_params, "invalid_params", codes::category_numbers[0]},
    {Category::unsupported, "unsupported", codes::category_numbers[1]},
    {Category::invalid_input, "invalid_input", codes::category_numbers[2]},
    {Category::invalid_output, "invalid_output", codes::category_numbers[3]},
    {Category::numerical, "numerical", codes::category_numbers[4]},
    {Category::timeout_cancelled, "timeout_cancelled", codes::category_numbers[5]},
    {Category::crash, "crash", codes::category_numbers[6]},
    {Category::internal, "internal", codes::category_numbers[7]},
}};

/// The error being handled where an `Error` is made: its cause.
json current_cause() noexcept {
    try {
        if (auto e = std::current_exception()) std::rethrow_exception(e);
    } catch (const Error& e) {
        return e.object();
    } catch (...) {
    }
    return nullptr;
}

const json& reason(const json& e) {
    const json* at = &e;
    while (at->contains("cause") && (*at)["cause"].is_object()) {
        const std::string code = at->value("code", "");
        if (code != codes::host::service_failed.text && code != codes::host::module_error.text) break;
        at = &(*at)["cause"];
    }
    return *at;
}

json standard_error(const char* kind, const char* what) {
    return {{"code", codes::module::unhandled_exception.text},
            {"category", "crash"},
            {"message", std::string(what)},
            {"details", {{"exception", kind}, {"what", what}}}};
}

}  // namespace

std::string_view name(Category c) noexcept { return categories[static_cast<std::size_t>(c)].name; }

Category category(std::string_view n) noexcept {
    for (const auto& e : categories)
        if (e.name == n) return e.category;
    return Category::internal;
}

int rpc_number(Category c) noexcept { return categories[static_cast<std::size_t>(c)].number; }

Error::Error(const Code& code, std::string message, json details)
    : code_(code.text),
      category_(code.category.value_or(Category::internal)),
      message_(std::move(message)) {
    finish(std::move(details));
    if (!code.category && object_.contains("cause")) {
        category_ = fem::category(object_["cause"].value("category", "internal"));
        object_["category"] = name(category_);
    }
}

Error::Error(std::string code, Category category, std::string message, json details)
    : code_(std::move(code)), category_(category), message_(std::move(message)) {
    finish(std::move(details));
}

Error::Error(const json& inner, json whole)
    : code_(inner.value("code", std::string(codes::host::service_failed.text))),
      category_(fem::category(inner.value("category", "internal"))),
      message_(inner.value("message", "the service failed")),
      text_(code_ + ": " + message_),
      object_(std::move(whole)) {}

void Error::finish(json details) {
    text_ = code_ + ": " + message_;
    object_ = {{"code", code_}, {"category", name(category_)}, {"message", message_}};
    if (!details.is_null() && !details.empty()) object_["details"] = std::move(details);
    if (json cause = current_cause(); !cause.is_null()) object_["cause"] = std::move(cause);
}

json Error::details() const {
    const json& e = reason(object_);
    return e.contains("details") ? e["details"] : json(nullptr);
}

ServiceError::ServiceError(json error) : Error(reason(error), error) {}

Cancelled::Cancelled() : Error(codes::runtime::cancelled, "the call was cancelled") {}

json current_error_object() noexcept {
    try {
        try {
            throw;
        } catch (const Error& e) {
            return e.object();
        } catch (const std::bad_alloc&) {
            return {{"code", codes::module::out_of_memory.text},
                    {"category", name(codes::module::out_of_memory.category.value_or(Category::crash))},
                    {"message", "out of memory"}};
        } catch (const std::exception& e) {
            return standard_error("std::exception", e.what());
        } catch (...) {
            return standard_error("unknown", "unknown exception");
        }
    } catch (...) {
        return nullptr;  // no memory even for the message
    }
}

}  // namespace fem
