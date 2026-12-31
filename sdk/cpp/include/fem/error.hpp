#pragma once
/// Errors with a code, for the kernel and the user (D-106, D-107).
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fem/json.hpp>

namespace fem {

/// The eight kinds of error (D-096).
enum class Category {
    invalid_params,
    unsupported,
    invalid_input,
    invalid_output,
    numerical,
    timeout_cancelled,
    crash,
    internal,
};

/// The category's name on the wire.
std::string_view name(Category c) noexcept;
/// The category with this name; `internal` for an unknown one.
Category category(std::string_view name) noexcept;
/// The JSON-RPC number of a category.
int rpc_number(Category c) noexcept;

/// One entry of the error catalog; see `fem::codes`.
struct Code {
    std::string_view text;
    /// Empty for codes that take the category of their cause.
    std::optional<Category> category{};
};

/// An error the kernel and the user understand.
///
///     throw fem::Error(fem::codes::linalg::not_converged, "no convergence",
///                      {{"iterations", 500}, {"residual", 3e-4}});
///     throw fem::Error("mylab.diffusion.negative_k", fem::Category::invalid_input, "k(x) < 0");
///
/// Thrown inside a `catch` of another `fem::Error`, it keeps that one as its cause.
class Error : public std::exception {
public:
    Error(const Code& code, std::string message, json details = nullptr);
    /// A code of your own starts with your module's id.
    Error(std::string code, Category category, std::string message, json details = nullptr);

    /// The error that an error object describes.
    static Error from_object(const json& object) { return Error(object, object); }

    /// Adds advice on how to fix it: `throw Error(...).hint("raise max_iterations")`.
    Error& hint(std::string text) {
        object_["hint"] = std::move(text);
        return *this;
    }

    /// Says whether a smaller time step may help; left out, errors of the
    /// category numerical may.
    Error& recoverable(bool yes) {
        object_["recoverable"] = yes;
        return *this;
    }

    const char* what() const noexcept override { return text_.c_str(); }
    const std::string& code() const noexcept { return code_; }
    Category category() const noexcept { return category_; }
    const std::string& message() const noexcept { return message_; }
    /// The numbers behind the error; an object or null.
    json details() const;
    /// The error object of the wire (schema `fem://error/1.0`).
    const json& object() const noexcept { return object_; }

    bool is(const Code& c) const noexcept { return code_ == c.text; }

protected:
    /// Shows `inner` and sends `whole`.
    Error(const json& inner, json whole);

private:
    void finish(json details);

    std::string code_;
    Category category_;
    std::string message_;
    std::string text_;
    json object_;
};

/// A service call failed. `code()` is the reason, without the kernel's wrappers
/// around it; `object()` is the whole error object.
class ServiceError : public Error {
public:
    explicit ServiceError(json error);
};

/// The kernel cancelled this call. Let it pass: the SDK answers for you.
class Cancelled : public Error {
public:
    Cancelled();
};

/// The error object of whatever is being handled; call it inside a `catch`.
json current_error_object() noexcept;

}  // namespace fem
